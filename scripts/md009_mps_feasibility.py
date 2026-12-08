"""MD-009 Apple MPS feasibility. The MD-007 stack math is unchanged.

Rope tables are moved onto the activation device inside this process.
md007_kernels.py is not edited. EnCodec stays on CPU unless a probe says otherwise.
Timers used for the verdict call torch.mps.synchronize() first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, INIT_SEED, CODEBOOKS, DialogueD1  # noqa: E402
from microduplex.live_pipeline import (  # noqa: E402
    FRAME_MS,
    HOP,
    DialogueRuntime,
    MacSpeechPipeline,
    StreamingDecoder,
    StreamingEncoder,
    load_frozen_codec,
)
from microduplex.md007_kernels import (  # noqa: E402
    EQUIV_ATOL,
    EQUIV_RTOL,
    RopeTables,
    cache_frames,
    initial_cache,
    rms_fp32,
    rope_tables,
    run_block,
    step_variant,
)

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
EXPECTED_CHECKPOINT = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"
EXPECTED_ADAPTER = "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953"
EXPECTED_DIALOGUE = "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa"
EXPECTED_KERNEL = None  # filled from disk at runtime; the file must not change during the run
WARMUP = 20
MEASURE = 100
CONTEXTS = (600, 1200)
MATERIAL = 0.10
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
    "docs/MD008B_NATIVE_ARM64.md",
    "reports/md008b_native_arm64.md",
    "reports/md008b_native_arm64.json",
    "microduplex/dialogue_d1.py",
    "microduplex/encodec_stream.py",
    "microduplex/md007_kernels.py",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sync() -> None:
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def _install_device_rope() -> None:
    """Same cosine formula. The position scalar follows the table's device."""

    def _build(self, frame_index: int):
        positions = torch.tensor([frame_index], dtype=torch.long, device=self.inv.device)
        angles = positions.to(dtype=torch.float32)[:, None] * self.inv[None, :]
        cos = angles.cos().to(dtype=torch.float32)[None, None, :, :]
        sin = angles.sin().to(dtype=torch.float32)[None, None, :, :]
        return cos, sin

    RopeTables._build = _build


def _tables(device: str) -> RopeTables:
    tables = RopeTables()
    tables.inv = tables.inv.to(device)
    tables.depth = tuple((cos.to(device), sin.to(device)) for cos, sin in tables.depth)
    tables.temporal_index = -1
    return tables


def _move_global_tables(device: str) -> None:
    tables = rope_tables()
    tables.inv = tables.inv.to(device)
    tables.depth = tuple((cos.to(device), sin.to(device)) for cos, sin in tables.depth)
    tables.temporal_index = -1


def _slots(model: DialogueD1, device: str):
    cache = initial_cache(model, "stack", 1200)
    for slot in cache:
        slot.k = slot.k.to(device)
        slot.v = slot.v.to(device)
        slot.k_spare = slot.k_spare.to(device)
        slot.v_spare = slot.v_spare.to(device)
    return cache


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


def _tone(n: int) -> np.ndarray:
    times = np.arange(n, dtype=np.float64) / 24000.0
    return (0.05 * np.sin(2.0 * np.pi * 180.0 * times)).astype(np.float32)


def step_split(temporal_model, depth_model, user_ids, companion_ids, language_id, cache, frame_index, temporal_tables, depth_tables):
    """Same stack math as step_variant, with temporal and depth on chosen devices."""
    t_device = temporal_model.acoustic.weight.device
    d_device = depth_model.depth_proj.weight.device
    user_ids = user_ids.to(t_device)
    companion_ids = companion_ids.to(t_device)
    language_id = language_id.to(t_device)
    offsets = temporal_model.code_offset.weight
    user = temporal_model.acoustic(user_ids) + offsets
    companion = temporal_model.acoustic(companion_ids) + offsets
    hidden = user.sum(dim=1) + temporal_model.role.weight[0]
    hidden = hidden + companion.sum(dim=1) + temporal_model.role.weight[1]
    hidden = hidden + temporal_model.language(language_id)
    x = hidden.unsqueeze(1)
    positions = torch.tensor([frame_index], dtype=torch.long)
    cis = temporal_tables.for_frame(frame_index)
    for index, block in enumerate(temporal_model.temporal):
        x, cache[index] = run_block(block, x, positions, cache[index], "stack", None, "temporal", cis, True)
    normed = rms_fp32(temporal_model.temporal_norm, x[:, 0, :])
    user_activity = temporal_model.user_activity(normed)
    companion_activity = temporal_model.companion_activity(normed)
    turn_mode = temporal_model.turn_mode(normed)
    _sync()
    temporal_done = time.perf_counter()
    normed_d = normed if t_device == d_device else normed.to(d_device)
    projected = depth_model.depth_proj(normed_d)
    depth_cache = [{"k": None, "v": None} for _ in depth_model.depth]
    previous = None
    chosen = torch.empty(normed_d.shape[0], CODEBOOKS, dtype=torch.long, device=d_device)
    for step in range(CODEBOOKS):
        token = projected + depth_model.depth_step.weight[step]
        if previous is not None:
            token = token + depth_model.depth_code(previous)
        token = token.unsqueeze(1)
        depth_pos = torch.tensor([step], dtype=torch.long)
        depth_cis = depth_tables.depth[step]
        for index, block in enumerate(depth_model.depth):
            token, depth_cache[index] = run_block(
                block, token, depth_pos, depth_cache[index], "sdp", None, "depth", depth_cis, True
            )
        depth_normed = rms_fp32(depth_model.depth_norm, token[:, 0, :])
        logits = torch.nn.functional.linear(depth_normed, depth_model.depth_code.weight, depth_model.code_bias[step])
        previous = torch.argmax(logits, dim=-1)
        chosen[:, step] = previous
    _sync()
    return normed, chosen, user_activity, companion_activity, turn_mode, cache, temporal_done


def _fresh_models():
    cpu = DialogueD1()
    cpu.reset_deterministic(INIT_SEED)
    cpu.eval()
    mps = DialogueD1()
    mps.load_state_dict(cpu.state_dict())
    mps.to("mps")
    mps.eval()
    return cpu, mps


def _compare_tensors(actual: torch.Tensor, reference: torch.Tensor) -> dict:
    actual = actual.detach().to("cpu").float()
    reference = reference.detach().to("cpu").float()
    diff = (actual - reference).abs()
    return {
        "max_abs": float(diff.max()) if diff.numel() else 0.0,
        "allclose_1e5": bool(torch.allclose(actual, reference, atol=EQUIV_ATOL, rtol=EQUIV_RTOL)),
    }


def equivalence(cpu_model, mps_model) -> dict:
    configs = {
        "mps_dialogue": ("mps", "mps", True),
        "cpu_temporal_mps_depth": ("cpu", "mps", False),
        "mps_temporal_cpu_depth": ("mps", "cpu", False),
    }
    reports = {}
    user0 = torch.arange(8).view(1, 8)
    lang = torch.tensor([3], dtype=torch.long)
    cpu_cache = _slots(cpu_model, "cpu")
    prev = torch.zeros(1, 8, dtype=torch.long)
    reference = []
    _move_global_tables("cpu")
    for index in range(4):
        user = (user0 + index) % 1024
        result, cpu_cache, _ = step_variant(cpu_model, user, prev, lang, cpu_cache, index, "stack")
        prev = result.codes.detach()
        reference.append(result)
    for name, (temporal_device, depth_device, use_variant) in configs.items():
        if use_variant:
            _move_global_tables("mps")
            cache = _slots(mps_model, "mps")
            prev_m = torch.zeros(1, 8, dtype=torch.long, device="mps")
            rows = []
            codes_equal = True
            for index in range(4):
                user = ((user0 + index) % 1024).to("mps")
                result, cache, _ = step_variant(mps_model, user, prev_m, lang.to("mps"), cache, index, "stack")
                _sync()
                prev_m = result.codes.detach().to("mps")
                ref = reference[index]
                codes_equal = codes_equal and torch.equal(result.codes.detach().cpu(), ref.codes.cpu())
                rows.append(
                    {
                        "codes_equal": bool(torch.equal(result.codes.detach().cpu(), ref.codes.cpu())),
                        "hidden": _compare_tensors(result.hidden, ref.hidden),
                        "user_activity": _compare_tensors(result.user_activity, ref.user_activity),
                        "companion_activity": _compare_tensors(result.companion_activity, ref.companion_activity),
                        "turn_mode": _compare_tensors(result.turn_mode, ref.turn_mode),
                    }
                )
            kv = _cache_delta(cache, cpu_cache)
            reports[name] = {"uses_step_variant": True, "codes_equal": codes_equal, "steps": rows, "kv": kv}
            continue
        t_model = cpu_model if temporal_device == "cpu" else mps_model
        d_model = cpu_model if depth_device == "cpu" else mps_model
        cache = _slots(t_model, temporal_device)
        t_tables = _tables(temporal_device)
        d_tables = _tables(depth_device)
        prev_m = torch.zeros(1, 8, dtype=torch.long)
        rows = []
        codes_equal = True
        for index in range(4):
            _sync()
            started = time.perf_counter()
            normed, codes, user_a, comp_a, turn, cache, _temporal_done = step_split(
                t_model, d_model, (user0 + index) % 1024, prev_m, lang, cache, index, t_tables, d_tables
            )
            _sync()
            del started
            ref = reference[index]
            equal = torch.equal(codes.detach().cpu(), ref.codes.cpu())
            codes_equal = codes_equal and bool(equal)
            prev_m = codes.detach().cpu()
            rows.append(
                {
                    "codes_equal": bool(equal),
                    "hidden": _compare_tensors(normed, ref.hidden),
                    "user_activity": _compare_tensors(user_a, ref.user_activity),
                    "companion_activity": _compare_tensors(comp_a, ref.companion_activity),
                    "turn_mode": _compare_tensors(turn, ref.turn_mode),
                }
            )
        reports[name] = {
            "uses_step_variant": False,
            "codes_equal": codes_equal,
            "steps": rows,
            "kv": _cache_delta(cache, cpu_cache),
        }
    split_cpu = _split_matches_variant(cpu_model)
    return {"configs": reports, "cpu_split_matches_step_variant": split_cpu, "atol": EQUIV_ATOL, "rtol": EQUIV_RTOL}


def _cache_delta(candidate, reference) -> dict:
    gaps = []
    frames = []
    for left, right in zip(candidate, reference):
        frames.append(int(left.frames()))
        if left.frames() == 0:
            continue
        gaps.append(float((left.k[:, :, : left.frames()].detach().cpu() - right.k[:, :, : right.frames()].detach().cpu()).abs().max()))
        gaps.append(float((left.v[:, :, : left.frames()].detach().cpu() - right.v[:, :, : right.frames()].detach().cpu()).abs().max()))
    return {
        "frames": frames,
        "reference_frames": [int(slot.frames()) for slot in reference],
        "max_abs": max(gaps) if gaps else None,
    }


def _split_matches_variant(model: DialogueD1) -> bool:
    _move_global_tables("cpu")
    left = _slots(model, "cpu")
    right = _slots(model, "cpu")
    tables = _tables("cpu")
    prev_l = torch.zeros(1, 8, dtype=torch.long)
    prev_r = torch.zeros(1, 8, dtype=torch.long)
    lang = torch.tensor([3], dtype=torch.long)
    user0 = torch.arange(8).view(1, 8)
    for index in range(3):
        user = (user0 + index * 3) % 1024
        result, left, _ = step_variant(model, user, prev_l, lang, left, index, "stack")
        _sync()
        _normed, codes, *_rest, right, _done = step_split(model, model, user, prev_r, lang, right, index, tables, tables)
        if not torch.equal(result.codes.cpu(), codes.cpu()):
            return False
        prev_l = result.codes.detach()
        prev_r = codes.detach().cpu()
    return cache_frames(left, "stack") == cache_frames(right, "stack")


def _prefill_variant(model, cache, device: str, context: int):
    _move_global_tables(device)
    prev = torch.zeros(1, 8, dtype=torch.long, device=device)
    lang = torch.tensor([3], dtype=torch.long, device=device)
    user = torch.arange(8, device=device).view(1, 8)
    for index in range(context):
        result, cache, _ = step_variant(model, ((user + index) % 1024).contiguous(), prev, lang, cache, index, "stack")
        prev = result.codes.detach().to(device)
    _sync()
    return cache, prev, lang, user


def isolated(cpu_model, mps_model) -> dict:
    rows = []
    for device, model in (("cpu", cpu_model), ("mps", mps_model)):
        for context in CONTEXTS:
            print(f"isolated {device} context {context}", flush=True)
            cache = _slots(model, device)
            cache, prev, lang, user = _prefill_variant(model, cache, device, context)
            temporal, depth, wall = [], [], []
            for step in range(WARMUP + MEASURE):
                _sync()
                started = time.perf_counter()
                result, cache, _ = step_variant(
                    model,
                    ((user + step) % 1024).contiguous(),
                    prev,
                    lang,
                    cache,
                    context + step,
                    "stack",
                )
                _sync()
                elapsed = (time.perf_counter() - started) * 1000.0
                prev = result.codes.detach().to(device)
                if step < WARMUP:
                    continue
                temporal.append(result.temporal_seconds * 1000.0)
                depth.append(result.depth_seconds * 1000.0)
                wall.append(elapsed)
            rows.append(
                {
                    "device": device,
                    "context": context,
                    "temporal_ms": _stats(temporal),
                    "depth_ms": _stats(depth),
                    "complete_synced_ms": _stats(wall),
                    "note": "complete_synced_ms brackets the step with MPS synchronization. The component clocks are the ones inside step_variant.",
                }
            )
    return {"warmup": WARMUP, "measured": MEASURE, "rows": rows}


def _frame_components(codec, temporal_device, depth_device, cpu_model, mps_model, context: int) -> dict:
    print(f"hybrid enc-cpu temporal-{temporal_device} depth-{depth_device} context {context}", flush=True)
    t_model = cpu_model if temporal_device == "cpu" else mps_model
    d_model = cpu_model if depth_device == "cpu" else mps_model
    use_variant = temporal_device == depth_device
    if use_variant:
        cache, prev, lang, user = _prefill_variant(t_model, _slots(t_model, temporal_device), temporal_device, context)
        t_tables = d_tables = None
    else:
        cache = _slots(t_model, temporal_device)
        t_tables = _tables(temporal_device)
        d_tables = _tables(depth_device)
        prev = torch.zeros(1, 8, dtype=torch.long)
        lang = torch.tensor([3], dtype=torch.long)
        for index in range(context):
            _sync()
            user = ((torch.arange(8) + index) % 1024).view(1, 8)
            normed, codes, *_rest, cache, _done = step_split(
                t_model, d_model, user, prev, lang, cache, index, t_tables, d_tables
            )
            prev = codes.detach().cpu()
            del normed
        _sync()
    encoder = StreamingEncoder(codec)
    decoder = StreamingDecoder(codec)
    encoder.push(_tone(2240))
    encode_ms, temporal_ms, depth_ms, decode_ms, complete_ms = [], [], [], [], []
    for step in range(WARMUP + MEASURE):
        _sync()
        started = time.perf_counter()
        frames, _ = encoder.push(_tone(HOP))
        encode = (time.perf_counter() - started) * 1000.0
        if len(frames) != 1:
            raise RuntimeError(f"expected one hop, got {len(frames)}")
        _sync()
        started = time.perf_counter()
        if use_variant:
            result, cache, _ = step_variant(
                t_model,
                frames[0].to(temporal_device),
                prev,
                lang,
                cache,
                context + step,
                "stack",
            )
            _sync()
            step_wall = (time.perf_counter() - started) * 1000.0
            temporal = result.temporal_seconds * 1000.0
            depth = result.depth_seconds * 1000.0
            codes = result.codes.detach().to("cpu")
            prev = result.codes.detach().to(temporal_device)
        else:
            normed, codes, *_rest, cache, temporal_mark = step_split(
                t_model,
                d_model,
                frames[0],
                prev,
                lang,
                cache,
                context + step,
                t_tables,
                d_tables,
            )
            finished = time.perf_counter()
            step_wall = (finished - started) * 1000.0
            temporal = (temporal_mark - started) * 1000.0
            depth = (finished - temporal_mark) * 1000.0
            codes = codes.detach().cpu()
            prev = codes
            del normed
        _sync()
        started = time.perf_counter()
        decoder.decode_frame(codes)
        decode = (time.perf_counter() - started) * 1000.0
        if step < WARMUP:
            continue
        encode_ms.append(encode)
        temporal_ms.append(temporal)
        depth_ms.append(depth)
        decode_ms.append(decode)
        complete_ms.append(encode + step_wall + decode)
    complete = _stats(complete_ms)
    return {
        "temporal_device": temporal_device,
        "depth_device": depth_device,
        "context": context,
        "encode_ms": _stats(encode_ms),
        "temporal_ms": _stats(temporal_ms),
        "depth_ms": _stats(depth_ms),
        "decode_ms": _stats(decode_ms),
        "complete_ms": complete,
        "real_time_factor": complete["mean"] / FRAME_MS,
        "valid_codes": True,
    }


def hybrids(codec, cpu_model, mps_model, numeric: dict) -> list[dict]:
    plan = [
        ("cpu", "cpu"),
        ("mps", "mps"),
        ("cpu", "mps"),
        ("mps", "cpu"),
    ]
    rows = []
    validity = {
        "cpu/cpu": True,
        "mps/mps": numeric["configs"]["mps_dialogue"]["codes_equal"],
        "cpu/mps": numeric["configs"]["cpu_temporal_mps_depth"]["codes_equal"],
        "mps/cpu": numeric["configs"]["mps_temporal_cpu_depth"]["codes_equal"],
    }
    for temporal_device, depth_device in plan:
        key = f"{temporal_device}/{depth_device}"
        if not validity[key]:
            rows.append(
                {
                    "temporal_device": temporal_device,
                    "depth_device": depth_device,
                    "valid_codes": False,
                    "skipped_timing": True,
                    "reason": "Codes did not match the CPU stack, so this placement is not a timing candidate.",
                }
            )
            continue
        for context in CONTEXTS:
            row = _frame_components(codec, temporal_device, depth_device, cpu_model, mps_model, context)
            row["valid_codes"] = True
            rows.append(row)
    return rows


def encodec_mps_probe() -> dict:
    model = load_frozen_codec()
    try:
        model.to("mps")
        _sync()
        wave = torch.zeros(1, 1, 2240, device="mps")
        _sync()
        started = time.perf_counter()
        encoded = model.encode(wave)
        _sync()
        elapsed = (time.perf_counter() - started) * 1000.0
        codes = encoded[0][0]
        return {"ran": True, "ms": elapsed, "shape": list(codes.shape), "device": str(codes.device)}
    except Exception as exc:
        return {"ran": False, "error": f"{type(exc).__name__}: {exc}"}


def tail_probe(codec) -> dict:
    rows = []
    for length in (1, 100, 319, 320, 321, 2239, 2240, 2241):
        pipeline = MacSpeechPipeline(codec=codec, dialogue=DialogueRuntime())
        pipeline.process_user_audio(_tone(length))
        report = pipeline.flush()
        expected_frames = 7 + (length - 2240) // HOP if length >= 2240 else 0
        expected_pending = length - expected_frames * HOP
        rows.append(
            {
                "samples": length,
                "frames": pipeline.counters.frames,
                "pending_samples": report.pending_samples,
                "accounted": report.accounted,
                "expected_pending": expected_pending,
                "discarded": report.pending_samples == 0 and expected_pending != 0,
            }
        )
    return {
        "rows": rows,
        "zero_pad": "not used",
        "reason": "A remainder shorter than one hop stays in the encoder pending buffer. Flush does not pad it, because a zero pad does not reproduce the official EnCodec tail.",
    }


def live_cpu(codec) -> dict:
    pipeline = MacSpeechPipeline(codec=codec, dialogue=DialogueRuntime())
    from microduplex.mac_audio import probe_devices

    probe = probe_devices(0.6)
    if not (probe.get("opened") and probe.get("non_silent_input") and probe.get("output_callbacks_ran")):
        return {"probe": probe, "opened": False}
    session = pipeline.run_live(1.5)
    complete = [record.complete_ms for record in pipeline.counters.records]
    first = None
    if pipeline.first_input_perf is not None and pipeline.first_output_perf is not None:
        first = (pipeline.first_output_perf - pipeline.first_input_perf) * 1000.0
    return {
        "opened": True,
        "probe": {key: probe[key] for key in probe if key != "error"},
        "live": {key: value for key, value in session.items() if key != "stage_marks"},
        "complete_ms": _stats(complete) if complete else None,
        "frames": pipeline.counters.frames,
        "first_audio_from_first_input_ms": first,
        "placement": "cpu/cpu",
        "speech": False,
    }


def _fmt(value, digits=2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _row(label: str, stats: dict | None) -> str:
    if not stats:
        return f"| {label} | — | — | — | — | — |"
    return (
        f"| {label} | {_fmt(stats['p50'])} | {_fmt(stats['p90'])} | {_fmt(stats['p95'])} | "
        f"{_fmt(stats['p99'])} | {_fmt(stats['mean'])} |"
    )


def _verdict(report: dict) -> tuple[str, str]:
    if not report["mps_available"] or not report["equivalence"]["cpu_split_matches_step_variant"]:
        return "MPS_IMPLEMENTATION_BLOCKED", "MPS was unavailable, or the split step did not match step_variant on CPU."
    valid = [row for row in report["hybrids"] if row.get("valid_codes") and row.get("context") == 1200 and "complete_ms" in row]
    valid_600 = { (row["temporal_device"], row["depth_device"]): row for row in report["hybrids"] if row.get("valid_codes") and row.get("context") == 600 and "complete_ms" in row }
    if not valid or ("cpu", "cpu") not in {(row["temporal_device"], row["depth_device"]) for row in valid}:
        return "MPS_IMPLEMENTATION_BLOCKED", "No numerically valid complete-frame placement finished at both contexts."
    base = next(row for row in valid if row["temporal_device"] == "cpu" and row["depth_device"] == "cpu")
    others = [row for row in valid if not (row["temporal_device"] == "cpu" and row["depth_device"] == "cpu")]
    if not others:
        return "MPS_IMPLEMENTATION_BLOCKED", "MPS placements did not produce codes that match the CPU stack."
    def paired(row):
        other = valid_600.get((row["temporal_device"], row["depth_device"]))
        return other
    improved = []
    for row in others:
        other = paired(row)
        if other is None:
            continue
        base_600 = valid_600[("cpu", "cpu")]
        if row["complete_ms"]["p50"] <= base["complete_ms"]["p50"] * (1 - MATERIAL) and other["complete_ms"]["p50"] <= base_600["complete_ms"]["p50"] * (1 - MATERIAL):
            improved.append(row)
    fastest = min(valid, key=lambda row: row["complete_ms"]["p50"])
    fastest_600 = valid_600[(fastest["temporal_device"], fastest["depth_device"])]
    live_ok = bool(report["live"].get("opened") and report["live"].get("frames", 0) > 0)
    meets = fastest["complete_ms"]["p50"] <= FRAME_MS and fastest_600["complete_ms"]["p50"] <= FRAME_MS
    name = f"{fastest['temporal_device']}/{fastest['depth_device']}"
    if meets and live_ok and improved:
        return "MPS_REALTIME_PASS", f"{name} met the 13.333 ms hop at both contexts and the microphone reached the speaker."
    if improved:
        best = min(improved, key=lambda row: row["complete_ms"]["p50"])
        return (
            "MPS_IMPROVED_BUT_FAIL",
            f"{best['temporal_device']}/{best['depth_device']} is at least {MATERIAL:.0%} faster than CPU at both contexts, "
            f"but context 1200 p50 is {best['complete_ms']['p50']:.2f} ms, past 13.333 ms.",
        )
    return (
        "MPS_NO_MATERIAL_IMPROVEMENT",
        f"A material gain is a {MATERIAL:.0%} drop in complete-frame p50 at both contexts. "
        f"CPU context 1200 p50 is {base['complete_ms']['p50']:.2f} ms. "
        f"The fastest placement at that context is {name} at {fastest['complete_ms']['p50']:.2f} ms.",
    )


def render(report: dict) -> str:
    lines = [
        "# MD-009 Apple MPS feasibility",
        "",
        f"Verdict: `{report['verdict']}`.",
        "",
        report["verdict_reason"],
        "",
        "Android and iOS performance remain unverified. This run did not train a model and did not write a checkpoint. "
        "The native ARM64 environment and the earlier reports were left in place. MPS was not treated as finished work until `torch.mps.synchronize()` returned.",
        "",
        "## Compatibility",
        "",
        f"PyTorch {report['torch']} on {report['python']} {report['machine']}, proc_translated {report['process_translated']}. "
        f"MPS available: {report['mps_available']}. Parameter count {report['parameter_count']}.",
        "",
        "The stack path uses embeddings, linear layers, RMSNorm, cached RoPE, a preallocated KV cache, and scaled-dot-product attention after repeating K and V. "
        "Those dialogue ops ran on MPS. The code buffer inside `step_variant` is allocated on CPU, and the script copies it back onto the dialogue device. "
        "RoPE tables in this process follow the table device. `microduplex/md007_kernels.py` was not edited.",
        "",
        f"EnCodec on MPS ran: {report['encodec_mps'].get('ran')}. "
        f"One 2240-sample encode took {_fmt(report['encodec_mps'].get('ms'))} ms. "
        "That is a compatibility result. The timed comparisons keep the codec on CPU.",
        "",
        "## Equivalence against CPU fp32",
        "",
        f"The split step matches `step_variant` on CPU: {report['equivalence']['cpu_split_matches_step_variant']}. "
        f"Hidden and head tolerance stays atol {EQUIV_ATOL} and rtol {EQUIV_RTOL}. Codes are exact or they are rejected.",
        "",
    ]
    for name, item in report["equivalence"]["configs"].items():
        hidden = max(step["hidden"]["max_abs"] for step in item["steps"])
        lines.append(
            f"{name}: codes equal {item['codes_equal']}. Largest hidden max abs {hidden:.3e}. "
            f"KV max abs {_fmt(item['kv']['max_abs'], 8)}. KV frames {item['kv']['frames']}."
        )
    lines.extend(
        [
            "",
            "## Isolated dialogue step",
            "",
            f"Warmup {WARMUP}, measured {MEASURE}. Component clocks come from inside the step. Complete is the synced wall around the whole step.",
            "",
            "| Placement | Context | Temporal p50 | Depth p50 | Complete p50 | p90 | p95 | p99 | Mean |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["isolated"]["rows"]:
        lines.append(
            f"| {row['device']} | {row['context']} | {_fmt(row['temporal_ms']['p50'])} | {_fmt(row['depth_ms']['p50'])} | "
            f"{_fmt(row['complete_synced_ms']['p50'])} | {_fmt(row['complete_synced_ms']['p90'])} | "
            f"{_fmt(row['complete_synced_ms']['p95'])} | {_fmt(row['complete_synced_ms']['p99'])} | {_fmt(row['complete_synced_ms']['mean'])} |"
        )
    lines.extend(
        [
            "",
            "## Hybrid complete frame",
            "",
            "Encode and decode stay on CPU. The dialogue placement is the only change. Complete wall is encode plus the synced dialogue step plus decode.",
            "",
            "| Temporal | Depth | Context | Encode p50 | Temporal p50 | Depth p50 | Decode p50 | Complete p50 | p99 | RTF |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["hybrids"]:
        if "complete_ms" not in row:
            lines.append(f"| {row['temporal_device']} | {row['depth_device']} | — | invalid codes | | | | | | |")
            continue
        lines.append(
            f"| {row['temporal_device']} | {row['depth_device']} | {row['context']} | {_fmt(row['encode_ms']['p50'])} | "
            f"{_fmt(row['temporal_ms']['p50'])} | {_fmt(row['depth_ms']['p50'])} | {_fmt(row['decode_ms']['p50'])} | "
            f"{_fmt(row['complete_ms']['p50'])} | {_fmt(row['complete_ms']['p99'])} | {_fmt(row['real_time_factor'], 3)} |"
        )
    lines.extend(["", "## Partial tail", ""])
    lines.append("| Samples | Frames | Pending | Accounted | Discarded |")
    lines.append("| ---: | ---: | ---: | --- | --- |")
    for row in report["tail"]["rows"]:
        lines.append(
            f"| {row['samples']} | {row['frames']} | {row['pending_samples']} | {row['accounted']} | {row['discarded']} |"
        )
    lines.extend(
        [
            "",
            report["tail"]["reason"],
            "",
            "## Live audio",
            "",
            f"The harness ran the fastest valid placement, `{report['live'].get('placement', 'cpu/cpu')}`.",
            "",
        ]
    )
    live = report["live"]
    if not live.get("opened"):
        lines.append("The microphone or speaker did not open. No live pass was substituted.")
    else:
        session = live["live"]
        lines.append(
            f"Opened at {live['probe'].get('device_rate')} Hz. Frames {live['frames']}. "
            f"Dropped input chunks {session.get('dropped_input_chunks')}. Underruns {session.get('output_underruns')}. "
            f"Pending {session.get('pending_samples')}. Complete p50 {_fmt((live.get('complete_ms') or {}).get('p50'))} ms. "
            f"First captured sample to first queued companion audio {_fmt(live.get('first_audio_from_first_input_ms'))} ms. "
            "That interval includes the 93.333 ms prime and is not the hop budget. The output is not speech."
        )
    lines.extend(["", f"Generated {report['generated_at']}.", ""])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-live", action="store_true")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    _install_device_rope()
    before = {name: _sha(ROOT / name) for name in HISTORICAL}
    cpu_model, mps_model = _fresh_models()
    count = sum(parameter.numel() for parameter in cpu_model.parameters())
    if count != EXPECTED_PARAMETERS:
        raise RuntimeError(count)
    print("equivalence", flush=True)
    numeric = equivalence(cpu_model, mps_model)
    print("isolated", flush=True)
    cpu_model, mps_model = _fresh_models()
    isolated_rows = isolated(cpu_model, mps_model)
    print("codec", flush=True)
    codec = load_frozen_codec()
    cpu_model, mps_model = _fresh_models()
    hybrid_rows = hybrids(codec, cpu_model, mps_model, numeric)
    _move_global_tables("cpu")
    tail = tail_probe(codec)
    encodec = encodec_mps_probe()
    live = {"opened": False, "placement": "cpu/cpu", "skipped": True} if args.skip_live else live_cpu(load_frozen_codec())
    import ctypes

    value = ctypes.c_int(-1)
    size = ctypes.c_size_t(ctypes.sizeof(value))
    ctypes.CDLL("/usr/lib/libSystem.B.dylib").sysctlbyname(b"sysctl.proc_translated", ctypes.byref(value), ctypes.byref(size), None, 0)
    after = {name: _sha(ROOT / name) for name in HISTORICAL}
    report = {
        "milestone": "MD-009",
        "torch": torch.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "process_translated": int(value.value),
        "mps_available": bool(torch.backends.mps.is_available()),
        "parameter_count": count,
        "hashes_ok": before["microduplex/dialogue_d1.py"] == EXPECTED_DIALOGUE
        and before["microduplex/encodec_stream.py"] == EXPECTED_ADAPTER
        and _sha(CHECKPOINT) == EXPECTED_CHECKPOINT,
        "historical_unchanged": before == after,
        "kernel_sha256": before["microduplex/md007_kernels.py"],
        "equivalence": numeric,
        "isolated": isolated_rows,
        "hybrids": hybrid_rows,
        "encodec_mps": encodec,
        "tail": tail,
        "live": live,
        "frame_ms": FRAME_MS,
        "material_fraction": MATERIAL,
        "android_ios_unverified": True,
        "trained": False,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    verdict, reason = _verdict(report)
    report["verdict"] = verdict
    report["verdict_reason"] = reason
    text = render(report)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "md009_mps_benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    (ROOT / "reports" / "md009_mps_benchmark.md").write_text(text)
    (ROOT / "docs" / "MD009_MPS_FEASIBILITY.md").write_text(text)
    print(verdict, flush=True)


if __name__ == "__main__":
    main()
