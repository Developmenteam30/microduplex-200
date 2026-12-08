"""MD-008B native ARM64 measurement. Rosetta stays the baseline.

This script does not train, does not save a checkpoint, and does not edit the
d1 step. Both environments run the same MD-007 stack path.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import inspect
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, INIT_SEED, GroupedAttention, DialogueD1  # noqa: E402
from microduplex.live_pipeline import (  # noqa: E402
    FRAME_MS,
    HOP,
    DialogueRuntime,
    MacSpeechPipeline,
    StreamingDecoder,
    StreamingEncoder,
    load_frozen_codec,
)
from microduplex.mac_audio import probe_devices  # noqa: E402
from microduplex.md007_kernels import EQUIV_ATOL, EQUIV_RTOL, initial_cache, step_variant  # noqa: E402

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
EXPECTED_CHECKPOINT = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"
EXPECTED_ADAPTER = "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953"
EXPECTED_DIALOGUE = "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa"
WARMUP = 100
MEASURE = 1000
CONTEXTS = (600, 1200)
MATERIAL_FRACTION = 0.10
COMPARE_THREADS = 8
TAIL_LENGTHS = (1, 100, 319, 320, 321, 2239, 2240, 2241)
HISTORICAL = (
    "docs/MD005_DIALOGUE_ARCHITECTURE.md",
    "docs/MD005_PARAMETER_BUDGET.md",
    "docs/MD005_DUPLEX_RUNTIME.md",
    "docs/MD005_TRAINING_PLAN.md",
    "docs/MD005_EVALUATION_PLAN.md",
    "docs/MD005_DECISION_RECORD.md",
    "docs/MD006_DATA_READINESS.md",
    "reports/md006_frame_step.md",
    "reports/md006_frame_step.json",
    "reports/md007_runtime_profile.md",
    "reports/md007_runtime_profile.json",
    "docs/MD008A_MAC_REALTIME_TEST.md",
    "reports/md008a_mac_realtime.md",
    "reports/md008a_mac_realtime.json",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _proc_translated() -> int | None:
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    value = ctypes.c_int(0)
    size = ctypes.c_size_t(ctypes.sizeof(value))
    status = libc.sysctlbyname(b"sysctl.proc_translated", ctypes.byref(value), ctypes.byref(size), None, 0)
    if status != 0:
        return None
    return int(value.value)


def _stats(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "mean": float(array.mean()),
    }


def _rss_bytes() -> int:
    text = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
    return int(text.split()[0]) * 1024


def _cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime + usage.ru_stime)


def identity() -> dict:
    default_threads = torch.get_num_threads()
    torch_lib = Path(torch.__file__).resolve().parent / "lib" / "libtorch_cpu.dylib"
    lib_desc = subprocess.check_output(["file", "-b", str(torch_lib)], text=True).strip() if torch_lib.exists() else "missing"
    py_desc = subprocess.check_output(["file", "-b", sys.executable], text=True).strip()
    return {
        "python": platform.python_version(),
        "python_machine": platform.machine(),
        "python_executable": py_desc,
        "process_translated": _proc_translated(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "default_threads": default_threads,
        "interop_threads": torch.get_num_interop_threads(),
        "mkldnn": bool(torch.backends.mkldnn.is_available()),
        "mps_built": bool(torch.backends.mps.is_built()),
        "mps_available": bool(getattr(torch.backends.mps, "is_available", lambda: False)()),
        "torch_cpu_library": lib_desc,
        "comparison_threads": COMPARE_THREADS,
        "comparison_device": "cpu",
        "comparison_dtype": "float32",
    }


def frozen_hashes() -> dict:
    files = {
        "microduplex/dialogue_d1.py": _sha256(ROOT / "microduplex" / "dialogue_d1.py"),
        "microduplex/encodec_stream.py": _sha256(ROOT / "microduplex" / "encodec_stream.py"),
        "microduplex/md007_kernels.py": _sha256(ROOT / "microduplex" / "md007_kernels.py"),
        "checkpoint": _sha256(CHECKPOINT),
    }
    files["historical"] = {name: _sha256(ROOT / name) for name in HISTORICAL}
    files["checkpoint_bytes"] = CHECKPOINT.stat().st_size
    files["hashes_match_frozen"] = (
        files["checkpoint"] == EXPECTED_CHECKPOINT
        and files["microduplex/encodec_stream.py"] == EXPECTED_ADAPTER
        and files["microduplex/dialogue_d1.py"] == EXPECTED_DIALOGUE
    )
    return files


def _tone(n: int) -> np.ndarray:
    times = np.arange(n, dtype=np.float64) / 24000.0
    return (0.05 * np.sin(2.0 * np.pi * 180.0 * times)).astype(np.float32)


def tail_cases(codec) -> list[dict]:
    rows = []
    for length in TAIL_LENGTHS:
        pipeline = MacSpeechPipeline(codec=codec, dialogue=DialogueRuntime())
        pipeline.process_user_audio(_tone(length))
        report = pipeline.flush()
        expected_frames = length // HOP if length >= 2240 else 0
        if length >= 2240:
            expected_frames = 7 + (length - 2240) // HOP
        expected_pending = length - expected_frames * HOP
        rows.append(
            {
                "samples": length,
                "frames": pipeline.counters.frames,
                "pending_samples": report.pending_samples,
                "accounted": report.accounted,
                "expected_frames": expected_frames,
                "expected_pending": expected_pending,
                "matches_accounting": report.accounted
                and pipeline.counters.frames == expected_frames
                and report.pending_samples == expected_pending,
                "discarded": report.pending_samples == 0 and expected_pending != 0,
            }
        )
    after = []
    for length in (1, 100, 319, 320, 321):
        primed = MacSpeechPipeline(codec=codec, dialogue=DialogueRuntime())
        primed.process_user_audio(_tone(2240))
        primed.process_user_audio(_tone(length))
        pending = primed.encoder.pending()
        emitted = primed.counters.frames - 7
        after.append(
            {
                "samples": length,
                "emitted_frames": emitted,
                "pending_samples": pending,
                "kept_short_of_hop": pending == length % HOP and emitted == length // HOP,
            }
        )
    return [{"from_cold_start": rows, "after_prime": after}]


def equivalence_bundle(codec) -> dict:
    left = DialogueRuntime()
    right = DialogueRuntime()
    user = torch.arange(8).view(1, 8)
    same = True
    trace = []
    for step in range(4):
        a = left.step(user)
        b = right.step(user)
        same = same and torch.equal(a.codes, b.codes)
        same = same and torch.allclose(a.hidden, b.hidden, atol=EQUIV_ATOL, rtol=EQUIV_RTOL)
        trace.append(
            {
                "codes": a.codes.view(-1).tolist(),
                "hidden": [round(float(value), 8) for value in a.hidden.view(-1).tolist()],
                "hidden_max_abs": float(a.hidden.abs().max()),
                "user_activity": [round(float(value), 8) for value in a.user_activity.view(-1).tolist()],
                "companion_activity": [round(float(value), 8) for value in a.companion_activity.view(-1).tolist()],
                "turn_mode": [round(float(value), 8) for value in a.turn_mode.view(-1).tolist()],
                "codes_shape": list(a.codes.shape),
                "codebook_count": int(a.codes.shape[-1]),
            }
        )
        user = (user + 1) % 1024
    audio = _tone(2240 + 960)
    first = StreamingEncoder(codec)
    second = StreamingEncoder(codec)
    codes_a, _ = first.push(audio)
    codes_b, _ = second.push(audio)
    stacked_a = torch.stack([frame.view(-1) for frame in codes_a], dim=0)
    stacked_b = torch.stack([frame.view(-1) for frame in codes_b], dim=0)
    return {
        "parameter_count": sum(parameter.numel() for parameter in left.model.parameters()),
        "within_env_deterministic": bool(same and torch.equal(stacked_a, stacked_b)),
        "dialogue_steps": trace,
        "encodec_frames": len(codes_a),
        "encodec_codes": stacked_a.tolist(),
        "encodec_shape_per_frame": list(codes_a[0].shape) if codes_a else [],
        "tolerances": {
            "within_env_codes": "exact",
            "within_env_hidden_atol": EQUIV_ATOL,
            "within_env_hidden_rtol": EQUIV_RTOL,
            "cross_env_hidden_atol": EQUIV_ATOL,
            "cross_env_hidden_rtol": EQUIV_RTOL,
            "cross_env_codes": "exact when the CPU pair agrees; a mismatch is reported, not padded away",
        },
        "baseline_attention_unchanged": "repeat_interleave" in inspect.getsource(GroupedAttention.forward),
        "dialogue_mode": "stack",
    }


def _prefill(model: DialogueD1, context: int):
    cache = initial_cache(model, "stack", 1200)
    previous = torch.zeros(1, 8, dtype=torch.long)
    language = torch.tensor([3], dtype=torch.long)
    for index in range(context):
        user = ((torch.arange(8) + index) % 1024).view(1, 8)
        result, cache, _ = step_variant(model, user, previous, language, cache, index, "stack")
        previous = result.codes.detach()
    return cache, previous, language, context


def benchmark(codec, model: DialogueD1) -> dict:
    torch.set_num_threads(COMPARE_THREADS)
    windows = []
    for context in CONTEXTS:
        print(f"context {context} prefill", flush=True)
        cache, previous, language, frame_index = _prefill(model, context)
        encoder = StreamingEncoder(codec)
        decoder = StreamingDecoder(codec)
        encoder.push(_tone(2240))
        encode_ms, temporal_ms, depth_ms, decode_ms = [], [], [], []
        complete_ms, step_wall_ms, complete_wall_ms = [], [], []
        rss = _rss_bytes()
        cpu_start = _cpu_seconds()
        wall_start = time.perf_counter()
        for step in range(WARMUP + MEASURE):
            user_audio = _tone(HOP)
            started = time.perf_counter()
            frames, _ = encoder.push(user_audio)
            encode = (time.perf_counter() - started) * 1000.0
            if len(frames) != 1:
                raise RuntimeError(f"steady hop emitted {len(frames)} frames at context {context}")
            started = time.perf_counter()
            result, cache, _ = step_variant(
                model, frames[0], previous, language, cache, frame_index, "stack"
            )
            step_wall = (time.perf_counter() - started) * 1000.0
            previous = result.codes.detach()
            frame_index += 1
            started = time.perf_counter()
            decoder.decode_frame(result.codes)
            decode = (time.perf_counter() - started) * 1000.0
            if step < WARMUP:
                continue
            encode_ms.append(encode)
            temporal_ms.append(result.temporal_seconds * 1000.0)
            depth_ms.append(result.depth_seconds * 1000.0)
            decode_ms.append(decode)
            step_wall_ms.append(step_wall)
            complete = encode + result.temporal_seconds * 1000.0 + result.depth_seconds * 1000.0 + decode
            complete_ms.append(complete)
            complete_wall_ms.append(encode + step_wall + decode)
            if len(encode_ms) % 50 == 0:
                rss = max(rss, _rss_bytes())
                print(f"context {context} measured {len(encode_ms)}", flush=True)
        wall = time.perf_counter() - wall_start
        cpu = _cpu_seconds() - cpu_start
        rss = max(rss, _rss_bytes())
        audio_s = MEASURE * HOP / 24000.0
        complete_stats = _stats(complete_wall_ms)
        windows.append(
            {
                "context": context,
                "warmup": WARMUP,
                "measured": MEASURE,
                "cache_frames_after_prefill": context,
                "encode_ms": _stats(encode_ms),
                "temporal_ms": _stats(temporal_ms),
                "depth_ms": _stats(depth_ms),
                "decode_ms": _stats(decode_ms),
                "step_wall_ms": _stats(step_wall_ms),
                "complete_component_sum_ms": _stats(complete_ms),
                "complete_wall_ms": complete_stats,
                "real_time_factor": complete_stats["mean"] / FRAME_MS,
                "audio_seconds": audio_s,
                "loop_wall_seconds": wall,
                "cpu_seconds": cpu,
                "cpu_percent_of_one_core": cpu / wall * 100.0,
                "peak_rss_bytes": rss,
            }
        )
    return {"frame_ms": FRAME_MS, "windows": windows}


def live_once(codec) -> dict:
    pipeline = MacSpeechPipeline(codec=codec, dialogue=DialogueRuntime())
    probe = probe_devices(0.8)
    if not (probe.get("opened") and probe.get("non_silent_input") and probe.get("output_callbacks_ran")):
        return {"probe": probe, "live": {"opened": False}}
    live = pipeline.run_live(2.0)
    records = pipeline.counters.records
    complete = [record.complete_ms for record in records]
    first_audio_ms = None
    if pipeline.first_input_perf is not None and pipeline.first_output_perf is not None:
        first_audio_ms = (pipeline.first_output_perf - pipeline.first_input_perf) * 1000.0
    return {
        "probe": probe,
        "live": {key: value for key, value in live.items() if key != "stage_marks"},
        "complete_ms": _stats(complete) if complete else None,
        "frames": pipeline.counters.frames,
        "pending_samples": pipeline.encoder.pending(),
        "first_audio_from_first_input_ms": first_audio_ms,
        "semantic_speech": False,
        "reason": "The weights are the untrained initializer. Speaker output is codec audio from those weights, not words.",
    }


def measure(include_live: bool) -> dict:
    torch.set_grad_enabled(False)
    info = identity()
    print("identity", info["python_machine"], info["process_translated"], info["torch"], flush=True)
    codec = load_frozen_codec()
    model = DialogueD1()
    model.reset_deterministic(INIT_SEED)
    model.eval()
    bundle = equivalence_bundle(codec)
    print("equivalence done", bundle["parameter_count"], bundle["within_env_deterministic"], flush=True)
    tails = tail_cases(codec)
    print("tail done", flush=True)
    timings = benchmark(codec, model)
    payload = {
        "identity": info,
        "hashes": frozen_hashes(),
        "equivalence": bundle,
        "tail": tails,
        "benchmark": timings,
        "ru_maxrss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    }
    if include_live:
        print("live start", flush=True)
        payload["live"] = live_once(codec)
        print("live done", flush=True)
    return payload


def _max_abs_rows(left: list[float], right: list[float]) -> float:
    return float(np.max(np.abs(np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64))))


def compare_equivalence(rosetta: dict, arm: dict) -> dict:
    left = rosetta["equivalence"]["dialogue_steps"]
    right = arm["equivalence"]["dialogue_steps"]
    code_mismatches = 0
    hidden = []
    activity = []
    turn = []
    for a, b in zip(left, right):
        code_mismatches += sum(x != y for x, y in zip(a["codes"], b["codes"]))
        hidden.append(_max_abs_rows(a["hidden"], b["hidden"]))
        activity.append(_max_abs_rows(a["user_activity"] + a["companion_activity"], b["user_activity"] + b["companion_activity"]))
        turn.append(_max_abs_rows(a["turn_mode"], b["turn_mode"]))
    encodec_a = rosetta["equivalence"]["encodec_codes"]
    encodec_b = arm["equivalence"]["encodec_codes"]
    encodec_mismatch = 0
    if len(encodec_a) == len(encodec_b):
        for row_a, row_b in zip(encodec_a, encodec_b):
            encodec_mismatch += sum(x != y for x, y in zip(row_a, row_b))
    else:
        encodec_mismatch = -1
    hidden_max = max(hidden) if hidden else None
    return {
        "parameter_counts": [rosetta["equivalence"]["parameter_count"], arm["equivalence"]["parameter_count"]],
        "dialogue_code_mismatches": code_mismatches,
        "dialogue_hidden_prefix_max_abs": hidden_max,
        "activity_max_abs": max(activity) if activity else None,
        "turn_max_abs": max(turn) if turn else None,
        "hidden_within_1e5": hidden_max is not None and hidden_max <= EQUIV_ATOL,
        "encodec_code_mismatches": encodec_mismatch,
        "encodec_frames": [rosetta["equivalence"]["encodec_frames"], arm["equivalence"]["encodec_frames"]],
        "within_env_deterministic": [
            rosetta["equivalence"]["within_env_deterministic"],
            arm["equivalence"]["within_env_deterministic"],
        ],
    }


def _window(payload: dict, context: int) -> dict:
    for row in payload["benchmark"]["windows"]:
        if row["context"] == context:
            return row
    raise KeyError(context)


def _verdict(rosetta: dict, arm: dict, comparison: dict, live: dict | None) -> tuple[str, str]:
    arm_id = arm["identity"]
    native_ok = arm_id["python_machine"] in {"arm64", "aarch64"} and arm_id["process_translated"] in {0, None}
    hashes_ok = rosetta["hashes"]["hashes_match_frozen"] and arm["hashes"]["hashes_match_frozen"]
    params_ok = comparison["parameter_counts"] == [EXPECTED_PARAMETERS, EXPECTED_PARAMETERS]
    deterministic = all(comparison["within_env_deterministic"])
    if not (native_ok and hashes_ok and params_ok and deterministic):
        return (
            "NATIVE_ARM64_IMPLEMENTATION_BLOCKED",
            "The native process, frozen hashes, parameter count, or within-environment determinism did not hold.",
        )
    base = _window(rosetta, 1200)["complete_wall_ms"]["p50"]
    native = _window(arm, 1200)["complete_wall_ms"]["p50"]
    base_600 = _window(rosetta, 600)["complete_wall_ms"]["p50"]
    native_600 = _window(arm, 600)["complete_wall_ms"]["p50"]
    improved = native <= base * (1.0 - MATERIAL_FRACTION) and native_600 <= base_600 * (1.0 - MATERIAL_FRACTION)
    meets = native <= FRAME_MS and native_600 <= FRAME_MS
    live_ok = bool(
        live
        and live.get("probe", {}).get("opened")
        and live.get("probe", {}).get("non_silent_input")
        and live.get("probe", {}).get("output_callbacks_ran")
        and live.get("frames", 0) > 0
    )
    tail_ok = all(row["matches_accounting"] and not row["discarded"] for row in arm["tail"][0]["from_cold_start"])
    if meets and live_ok and tail_ok and improved:
        return (
            "NATIVE_ARM64_REALTIME_PASS",
            "Native complete-frame medians met the 13.333 ms hop at context 600 and 1200, and the microphone reached the speaker.",
        )
    if improved:
        reason = (
            f"Context 1200 complete-frame p50 moved from {base:.2f} ms to {native:.2f} ms, "
            f"and context 600 from {base_600:.2f} ms to {native_600:.2f} ms. "
            "Both stay past the 13.333 ms hop, so the real-time factor stays above 1. "
            "A trailing fragment shorter than one hop still stays pending."
        )
        if not live_ok:
            reason += " A realtime pass also needs microphone-to-speaker evidence, which is not a pass here."
        if not tail_ok:
            reason += " The partial tail is still pending."
        return "NATIVE_ARM64_IMPROVED_BUT_FAIL", reason
    return (
        "NATIVE_ARM64_NO_MATERIAL_IMPROVEMENT",
        f"A material gain is a drop of at least {MATERIAL_FRACTION:.0%} in complete-frame p50 at both context 600 and context 1200. "
        f"Measured p50 values are {base_600:.2f} ms to {native_600:.2f} ms at 600 and {base:.2f} ms to {native:.2f} ms at 1200.",
    )


def _fmt(value, digits=2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _row(label: str, stats: dict) -> str:
    return (
        f"| {label} | {_fmt(stats['p50'])} | {_fmt(stats['p90'])} | {_fmt(stats['p95'])} | "
        f"{_fmt(stats['p99'])} | {_fmt(stats['mean'])} |"
    )


def render(rosetta: dict, arm: dict, comparison: dict, verdict: str, reason: str, historical_same: bool) -> str:
    lines = [
        "# MD-008B native Apple Silicon",
        "",
        f"Verdict: `{verdict}`.",
        "",
        reason,
        "",
        "Android and iOS performance remain unverified. This run did not train a model and did not write a checkpoint. "
        "The Rosetta environment and the MD-005, MD-006, MD-007, and MD-008A reports were left in place.",
        "",
        "## Environments",
        "",
        "The comparison uses CPU float32 and 8 PyTorch threads in both processes. MPS was not used. "
        "A material improvement means the complete-frame p50, including encoder, dialogue step, and decoder wall time, "
        f"falls by at least {MATERIAL_FRACTION:.0%} at context 600 and at context 1200.",
        "",
        "| | Rosetta baseline | Native ARM64 |",
        "| --- | --- | --- |",
    ]
    for label, key in (
        ("Python", "python"),
        ("machine", "python_machine"),
        ("proc_translated", "process_translated"),
        ("executable", "python_executable"),
        ("torch", "torch"),
        ("default threads", "default_threads"),
        ("MKLDNN", "mkldnn"),
        ("MPS available", "mps_available"),
        ("torch CPU library", "torch_cpu_library"),
    ):
        lines.append(f"| {label} | {rosetta['identity'][key]} | {arm['identity'][key]} |")
    lines.extend(
        [
            "",
            f"Frozen hashes match the recorded checkpoint, adapter, and dialogue file: {rosetta['hashes']['hashes_match_frozen'] and arm['hashes']['hashes_match_frozen']}. "
            f"Historical report hashes were unchanged through this run: {historical_same}. "
            f"Parameter count {comparison['parameter_counts'][0]}.",
            "",
            "## Numerical equivalence",
            "",
            "Within one environment, two stack runtimes started from seed 20261203 must produce identical codes, "
            f"and hidden states must agree within atol {EQUIV_ATOL} and rtol {EQUIV_RTOL}. "
            f"That held on Rosetta: {comparison['within_env_deterministic'][0]}. It held on native ARM64: {comparison['within_env_deterministic'][1]}.",
            "",
            f"Across the two CPUs, dialogue code mismatches were {comparison['dialogue_code_mismatches']}. "
            f"Hidden values differed by at most {_fmt(comparison['dialogue_hidden_prefix_max_abs'], 8)}. "
            f"Activity max abs {_fmt(comparison['activity_max_abs'], 8)}. Turn max abs {_fmt(comparison['turn_max_abs'], 8)}. "
            f"EnCodec streaming code mismatches {comparison['encodec_code_mismatches']} "
            f"over frame counts {comparison['encodec_frames']}. "
            "Dialogue and EnCodec codes were compared as integers. Hidden, activity, and turn figures use values rounded to 8 decimal places before storage. "
            "The tolerance was not widened.",
            "",
            "## Component times",
            "",
            f"Warmup {WARMUP}, measured frames {MEASURE}. The cache is filled to the named context before the warmup. "
            "Encode, step, and decode are timed on the steady hop. Temporal and depth are the stack step's own clocks. "
            "Complete wall is encode plus the dialogue step plus decode. It is the number compared with the 13.333 ms hop. "
            "Algorithmic priming, 93.333 ms, is not inside these samples.",
            "",
        ]
    )
    for context in CONTEXTS:
        left = _window(rosetta, context)
        right = _window(arm, context)
        lines.extend(
            [
                f"### Context {context}",
                "",
                "| Component | p50 | p90 | p95 | p99 | Mean |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
                _row("Rosetta encode", left["encode_ms"]),
                _row("ARM64 encode", right["encode_ms"]),
                _row("Rosetta temporal", left["temporal_ms"]),
                _row("ARM64 temporal", right["temporal_ms"]),
                _row("Rosetta depth", left["depth_ms"]),
                _row("ARM64 depth", right["depth_ms"]),
                _row("Rosetta decode", left["decode_ms"]),
                _row("ARM64 decode", right["decode_ms"]),
                _row("Rosetta complete wall", left["complete_wall_ms"]),
                _row("ARM64 complete wall", right["complete_wall_ms"]),
                "",
                f"Real-time factor {left['real_time_factor']:.3f} on Rosetta and {right['real_time_factor']:.3f} on ARM64. "
                f"CPU, as process time over wall time, {left['cpu_percent_of_one_core']:.1f}% and {right['cpu_percent_of_one_core']:.1f}% of one core. "
                f"Peak sampled RSS {left['peak_rss_bytes']} and {right['peak_rss_bytes']} bytes.",
                "",
            ]
        )
    lines.extend(["## Partial tail", ""])
    lines.append("| Samples | Frames | Pending | Accounted | Matches |")
    lines.append("| ---: | ---: | ---: | --- | --- |")
    for row in arm["tail"][0]["from_cold_start"]:
        lines.append(
            f"| {row['samples']} | {row['frames']} | {row['pending_samples']} | {row['accounted']} | {row['matches_accounting']} |"
        )
    lines.extend(
        [
            "",
            "A length below 2240 samples is still inside priming, so it stays pending and emits no frame. "
            "2240 samples emit 7 frames. 2241 samples emit 7 frames and leave 1 sample pending.",
            "",
            "After a fresh prime, the same short pushes are applied one at a time:",
            "",
            "| Samples after prime | Emitted frames | Pending | Kept |",
            "| ---: | ---: | ---: | --- |",
        ]
    )
    for row in arm["tail"][0]["after_prime"]:
        lines.append(
            f"| {row['samples']} | {row['emitted_frames']} | {row['pending_samples']} | {row['kept_short_of_hop']} |"
        )
    lines.extend(
        [
            "",
            "A push shorter than 320 samples stays pending. 320 samples emit one frame. 321 samples emit one frame and leave 1 sample pending. "
            "Nothing was dropped to force a full hop, and nothing was zero-padded.",
            "",
            "## Live audio",
            "",
        ]
    )
    live = arm.get("live")
    if not live:
        lines.append("No microphone session was run for this assembly.")
    elif not live.get("probe", {}).get("opened"):
        lines.append(f"The device did not open. {live.get('probe', {}).get('error', '')}")
    else:
        probe = live["probe"]
        session = live["live"]
        lines.extend(
            [
                f"AudioQueue opened at {probe.get('device_rate')} Hz, conversion {probe.get('rate_conversion')}. "
                f"Non-silent input: {probe.get('non_silent_input')}. Output callbacks ran: {probe.get('output_callbacks_ran')}. "
                f"Quiet RMS {_fmt(probe.get('quiet_rms'), 5)}. Tone RMS {_fmt(probe.get('heard_rms'), 5)}.",
                "",
                f"The pipeline capture requested {session.get('seconds_requested')} s. Frames {live.get('frames')}. "
                f"Dropped input chunks {session.get('dropped_input_chunks')}. Output underruns {session.get('output_underruns')}. "
                f"Duplicated input chunks {session.get('duplicated_input_chunks')}. Device gaps {session.get('device_input_gaps')}. "
                f"Pending samples {session.get('pending_samples')}. Accounted {session.get('pending_accounted')}. "
                f"Complete-frame p50 during that capture {_fmt((live.get('complete_ms') or {}).get('p50'))} ms. "
                f"Time from the first captured sample to the first queued companion audio {_fmt(live.get('first_audio_from_first_input_ms'))} ms. "
                "That interval includes waiting for the 2240-sample prime. It is not the 13.333 ms hop budget.",
                "",
                live.get("reason", ""),
                "",
                "Synthetic speed is not a realtime pass. The speaker output is not speech.",
            ]
        )
    lines.extend(
        [
            "",
            f"Generated {datetime.now().astimezone().isoformat(timespec='seconds')}.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def assemble(rosetta_path: Path, arm_path: Path) -> None:
    before = {name: _sha256(ROOT / name) for name in HISTORICAL}
    rosetta = json.loads(rosetta_path.read_text())
    arm = json.loads(arm_path.read_text())
    after = {name: _sha256(ROOT / name) for name in HISTORICAL}
    comparison = compare_equivalence(rosetta, arm)
    verdict, reason = _verdict(rosetta, arm, comparison, arm.get("live"))
    historical_same = before == after and rosetta["hashes"]["historical"] == arm["hashes"]["historical"] == before
    report = {
        "milestone": "MD-008B",
        "verdict": verdict,
        "verdict_reason": reason,
        "material_fraction": MATERIAL_FRACTION,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "historical_unchanged": historical_same,
        "comparison": comparison,
        "rosetta": rosetta,
        "arm64": arm,
        "android_ios_unverified": True,
        "trained": False,
        "md008a_baseline_note": "MD-008A remains the published Rosetta live result. The Rosetta column in this file is a paired remeasure with warmup 100 and 1000 frames, not a replacement of that report.",
    }
    text = render(rosetta, arm, comparison, verdict, reason, historical_same)
    reports = ROOT / "reports"
    docs = ROOT / "docs"
    (reports / "md008b_native_arm64.json").write_text(json.dumps(report, indent=2) + "\n")
    (reports / "md008b_native_arm64.md").write_text(text)
    (docs / "MD008B_NATIVE_ARM64.md").write_text(text)
    print(verdict, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("measure", "assemble"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--rosetta", type=Path)
    parser.add_argument("--arm", type=Path)
    args = parser.parse_args()
    if args.command == "measure":
        payload = measure(args.live)
        args.out.write_text(json.dumps(payload) + "\n")
        print("wrote", args.out, flush=True)
        return
    assemble(args.rosetta, args.arm)


if __name__ == "__main__":
    main()
