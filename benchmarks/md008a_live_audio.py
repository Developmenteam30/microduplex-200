"""MD-008A measurement. Synthetic frames run first, then the microphone and speaker.

The 30-minute trend is wall-clock time on the live device when the device opens.
It is a compute and capture trend. It is not a conversation test.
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

from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, GroupedAttention  # noqa: E402
from microduplex.live_pipeline import (  # noqa: E402
    FRAME_MS,
    HOP,
    PRIMING_MS,
    DialogueRuntime,
    MacSpeechPipeline,
    load_frozen_codec,
)
from microduplex.mac_audio import MODEL_RATE, AudioHardwareError, MacAudioDevice, convert_to_model_rate, probe_devices  # noqa: E402

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
EXPECTED_CHECKPOINT = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"
EXPECTED_ADAPTER = "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953"
EXPECTED_DIALOGUE = "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa"
INT8_DIALOGUE_BYTES = 26_535_228
PACKAGE_LIMIT = 200_000_000
DEVICE_BUFFERS = 3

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
)
FROZEN_CODE = (
    "microduplex/dialogue_d1.py",
    "microduplex/encodec_stream.py",
    "microduplex/md007_kernels.py",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sysctl(name: str) -> str:
    return subprocess.check_output(["sysctl", "-n", name], text=True).strip()


def _proc_translated() -> int:
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    value = ctypes.c_int(0)
    size = ctypes.c_size_t(ctypes.sizeof(value))
    status = libc.sysctlbyname(b"sysctl.proc_translated", ctypes.byref(value), ctypes.byref(size), None, 0)
    if status != 0:
        return -1
    return int(value.value)


def _audio_devices() -> dict:
    text = subprocess.check_output(["system_profiler", "SPAudioDataType"], text=True, errors="replace")
    devices = []
    current = None
    for raw in text.splitlines():
        if raw.startswith("        ") and not raw.startswith("          ") and raw.strip().endswith(":"):
            current = {"name": raw.strip()[:-1]}
            devices.append(current)
            continue
        if current is None or ":" not in raw:
            continue
        key, value = raw.strip().split(":", 1)
        current[key.strip()] = value.strip()
    default_input = next((item for item in devices if item.get("Default Input Device") == "Yes"), {})
    default_output = next((item for item in devices if item.get("Default Output Device") == "Yes"), {})
    return {"default_input": default_input, "default_output": default_output}


def machine_audit() -> dict:
    interpreter = subprocess.check_output(["file", "-b", sys.executable], text=True).strip()
    return {
        "model": _sysctl("hw.model"),
        "cpu": _sysctl("machdep.cpu.brand_string"),
        "logical_cpus": int(_sysctl("hw.ncpu")),
        "memory_bytes": int(_sysctl("hw.memsize")),
        "os": subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "python_machine": platform.machine(),
        "python_executable": interpreter,
        "process_translated": _proc_translated(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "mkldnn": bool(torch.backends.mkldnn.is_available()),
        "audio_devices": _audio_devices(),
    }


def hash_set() -> dict:
    files = {name: _sha256(ROOT / name) for name in (*HISTORICAL, *FROZEN_CODE)}
    files["checkpoint"] = _sha256(CHECKPOINT)
    return files


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _column_stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "p50": None, "p90": None, "p95": None, "p99": None, "mean": None}
    return {
        "n": len(values),
        "p50": _percentile(values, 50),
        "p90": _percentile(values, 90),
        "p95": _percentile(values, 95),
        "p99": _percentile(values, 99),
        "mean": float(np.mean(values)),
    }


def _record_stats(records) -> dict:
    stats = {
        name: _column_stats([getattr(record, name) for record in records])
        for name in ("encode_ms", "temporal_ms", "depth_ms", "decode_ms", "complete_ms")
    }
    audio_s = len(records) * HOP / MODEL_RATE
    compute_s = sum(record.complete_ms for record in records) / 1000.0
    stats["frames"] = len(records)
    stats["audio_seconds"] = audio_s
    stats["compute_seconds"] = compute_s
    stats["real_time_factor"] = (compute_s / audio_s) if audio_s else None
    if records:
        stats["cache_frames_last"] = records[-1].cache_frames
        stats["pending_samples_last"] = records[-1].pending_samples
    return stats


def _rss_bytes() -> int:
    text = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
    return int(text.split()[0]) * 1024


def _cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime + usage.ru_stime)


def _tone(n: int, hz: float, amplitude: float, phase: float = 0.0) -> np.ndarray:
    times = (np.arange(n, dtype=np.float64) + phase) / MODEL_RATE
    return (amplitude * np.sin(2.0 * np.pi * hz * times)).astype(np.float32)


def synthetic(pipeline: MacSpeechPipeline, measure_frames: int, fill_context: int) -> dict:
    pipeline.reset()
    short = pipeline.process_user_audio(np.zeros(100, dtype=np.float32))
    held = pipeline.flush()
    tail = {
        "fragment_samples": 100,
        "frames_emitted": len(short) + held.emitted_frames,
        "pending_samples": held.pending_samples,
        "accounted": held.accounted,
        "input_samples": held.input_samples,
        "solved": False,
        "reason": "A trailing fragment shorter than one 320-sample hop stays pending. Flush does not zero-pad it.",
    }
    pipeline.reset()
    prime_audio = _tone(2240, 180.0, 0.05)
    prime_started = time.perf_counter()
    primed = pipeline.process_user_audio(prime_audio)
    prime_compute_ms = (time.perf_counter() - prime_started) * 1000.0
    for index in range(20):
        pipeline.process_user_audio(_tone(HOP, 180.0, 0.05, phase=2240 + index * HOP))
    before = len(pipeline.counters.records)
    for index in range(measure_frames):
        pipeline.process_user_audio(_tone(HOP, 220.0, 0.05, phase=index * HOP))
    short_records = pipeline.counters.records[before:]
    while pipeline.counters.frames < fill_context:
        pipeline.process_user_audio(_tone(HOP, 260.0, 0.04, phase=pipeline.counters.frames * HOP))
        if pipeline.counters.frames % 200 == 0:
            print(f"fill context frames={pipeline.counters.frames}", flush=True)
    before = len(pipeline.counters.records)
    for index in range(measure_frames):
        pipeline.process_user_audio(_tone(HOP, 300.0, 0.04, phase=index * HOP))
    full_records = pipeline.counters.records[before:]
    final = pipeline.flush()
    return {
        "partial_tail": tail,
        "prime_burst_frames": len(primed),
        "prime_burst_compute_ms": prime_compute_ms,
        "algorithmic_priming_ms": PRIMING_MS,
        "frame_hop_ms": FRAME_MS,
        "device_buffer_ms": HOP / MODEL_RATE * 1000.0,
        "device_buffers_allocated": DEVICE_BUFFERS,
        "short_context": _record_stats(short_records),
        "full_context": _record_stats(full_records),
        "flush_pending_samples": final.pending_samples,
        "flush_accounted": final.accounted,
        "input_samples": pipeline.counters.input_samples,
        "companion_samples": pipeline.counters.companion_samples,
    }


def _trim_records(pipeline: MacSpeechPipeline) -> None:
    records = pipeline.counters.records
    if len(records) > 4000:
        del records[:-1000]


def live_session(pipeline: MacSpeechPipeline, seconds: float, interrupt_at: float | None, sample_every: float | None) -> dict:
    pipeline.reset()
    device = MacAudioDevice()
    held = np.zeros(0, dtype=np.float32)
    trend = []
    interrupt = None
    prime_available = None
    max_input_depth = 0
    max_output_depth = 0
    max_playback = 0
    started = time.perf_counter()
    cpu_origin = _cpu_seconds()
    try:
        device.start()
    except AudioHardwareError as exc:
        device.close()
        return {"opened": False, "error": str(exc), "status": exc.status}
    next_sample = started + (sample_every or 0.0)
    try:
        while time.perf_counter() - started < seconds:
            now = time.perf_counter()
            if interrupt_at is not None and interrupt is None and now - started >= interrupt_at:
                t0 = time.perf_counter()
                report = pipeline.interrupt()
                device_samples = device.drop_output()
                interrupt = {
                    "software_clear_ms": (time.perf_counter() - t0) * 1000.0,
                    "playback_clear_ms": report.clear_ms,
                    "playback_samples_dropped": report.dropped_samples,
                    "device_queue_samples_dropped": device_samples,
                    "cache_frames_after": report.cache_frames_after,
                    "frame_index_after": report.frame_index_after,
                    "device_buffer_ms": HOP / device.device_rate * 1000.0,
                    "device_buffers_still_playing": DEVICE_BUFFERS,
                }
            chunk = device.read(0.02)
            if chunk is not None:
                model_audio, held = convert_to_model_rate(chunk.samples, device.device_rate, held)
                will_prime = pipeline.counters.input_samples < 2240 <= pipeline.counters.input_samples + int(model_audio.size)
                if will_prime:
                    prime_available = time.perf_counter()
                pipeline.process_user_audio(model_audio)
                while pipeline.playback.chunks:
                    device.write(pipeline.playback.chunks.popleft())
            max_input_depth = max(max_input_depth, device.input_depth())
            max_output_depth = max(max_output_depth, device.output_depth())
            max_playback = max(max_playback, pipeline.playback.depth())
            if sample_every is not None and time.perf_counter() >= next_sample:
                recent = [record.complete_ms for record in pipeline.counters.records[-200:]]
                elapsed = time.perf_counter() - started
                point = {
                    "t_s": round(elapsed, 1),
                    "rss_bytes": _rss_bytes(),
                    "cpu_percent_of_one_core": round((_cpu_seconds() - cpu_origin) / max(elapsed, 1e-6) * 100.0, 1),
                    "frames": pipeline.counters.frames,
                    "cache_frames": pipeline.counters.records[-1].cache_frames if pipeline.counters.records else 0,
                    "pending_samples": pipeline.encoder.pending(),
                    "input_queue": device.input_depth(),
                    "output_queue": device.output_depth(),
                    "playback_chunks": pipeline.playback.depth(),
                    "dropped_input_chunks": device.dropped_input_chunks,
                    "output_underruns": device.output_underruns,
                    "duplicated_input_chunks": device.duplicated_input_chunks,
                    "device_input_gaps": device.device_input_gaps,
                    "complete_p50_ms": _percentile(recent, 50),
                    "complete_p95_ms": _percentile(recent, 95),
                }
                trend.append(point)
                next_sample = time.perf_counter() + sample_every
                print(
                    f"trend t={point['t_s']:.0f}s frames={point['frames']} rss={point['rss_bytes']} p50={point['complete_p50_ms']}",
                    flush=True,
                )
                _trim_records(pipeline)
                checkpoint = ROOT / "reports" / "md008a_trend_checkpoint.json"
                checkpoint.write_text(json.dumps(trend))
        if sample_every is not None:
            elapsed = time.perf_counter() - started
            recent = [record.complete_ms for record in pipeline.counters.records[-200:]]
            trend.append(
                {
                    "t_s": round(elapsed, 1),
                    "rss_bytes": _rss_bytes(),
                    "cpu_percent_of_one_core": round((_cpu_seconds() - cpu_origin) / max(elapsed, 1e-6) * 100.0, 1),
                    "frames": pipeline.counters.frames,
                    "cache_frames": pipeline.counters.records[-1].cache_frames if pipeline.counters.records else 0,
                    "pending_samples": pipeline.encoder.pending(),
                    "input_queue": device.input_depth(),
                    "output_queue": device.output_depth(),
                    "playback_chunks": pipeline.playback.depth(),
                    "dropped_input_chunks": device.dropped_input_chunks,
                    "output_underruns": device.output_underruns,
                    "duplicated_input_chunks": device.duplicated_input_chunks,
                    "device_input_gaps": device.device_input_gaps,
                    "complete_p50_ms": _percentile(recent, 50),
                    "complete_p95_ms": _percentile(recent, 95),
                }
            )
        tail = pipeline.flush()
        while pipeline.playback.chunks:
            device.write(pipeline.playback.chunks.popleft())
        time.sleep(0.05)
    finally:
        device.close()
    wall = time.perf_counter() - started
    first_input = pipeline.first_input_perf
    first_output = pipeline.first_output_perf
    return {
        "opened": True,
        "seconds_requested": seconds,
        "wall_seconds": wall,
        "device_rate": device.device_rate,
        "rate_conversion": device.rate_conversion,
        "input_callbacks": device.input_callbacks,
        "output_callbacks": device.output_callbacks,
        "dropped_input_chunks": device.dropped_input_chunks,
        "dropped_output_chunks": device.dropped_output_chunks,
        "duplicated_input_chunks": device.duplicated_input_chunks,
        "device_input_gaps": device.device_input_gaps,
        "output_underruns": device.output_underruns,
        "max_input_queue": max_input_depth,
        "max_output_queue": max_output_depth,
        "max_playback_chunks": max_playback,
        "held_device_samples": int(held.size),
        "pending_samples": tail.pending_samples,
        "pending_accounted": tail.accounted,
        "frames": pipeline.counters.frames,
        "input_samples": pipeline.counters.input_samples,
        "companion_samples": pipeline.counters.companion_samples,
        "captured_audio_seconds": pipeline.counters.input_samples / MODEL_RATE,
        "first_audio_from_first_input_ms": None
        if first_input is None or first_output is None
        else (first_output - first_input) * 1000.0,
        "prime_burst_compute_ms": None
        if prime_available is None or first_output is None
        else (first_output - prime_available) * 1000.0,
        "interrupt": interrupt,
        "trend": trend,
        "frame_stats": _record_stats(pipeline.counters.records),
    }


def _fmt(value, digits=2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _stats_row(label: str, stats: dict) -> str:
    return (
        f"| {label} | {_fmt(stats['p50'])} | {_fmt(stats['p90'])} | {_fmt(stats['p95'])} | "
        f"{_fmt(stats['p99'])} | {_fmt(stats['mean'])} |"
    )


def _markdown(report: dict) -> str:
    short = report["synthetic"]["short_context"]
    full = report["synthetic"]["full_context"]
    live = report["live"]
    trend = report["trend"]
    tail = report["synthetic"]["partial_tail"]
    duplex = report["duplex"]
    machine = report["machine"]
    lines = [
        "# MD-008A Mac real-time speech",
        "",
        f"Verdict: `{report['verdict']}`.",
        "",
        report["verdict_reason"],
        "",
        "Android and iOS performance remain unverified. This run did not train a model and did not write a checkpoint.",
        "",
        "## Machine",
        "",
        f"{machine['model']}, {machine['cpu']}, {machine['logical_cpus']} logical CPUs, {machine['memory_bytes']} bytes of memory. "
        f"macOS {machine['os']}. Python {machine['python']} reports `{machine['python_machine']}` and the executable is `{machine['python_executable']}`. "
        f"`sysctl.proc_translated` inside this process is {machine['process_translated']}. "
        f"PyTorch {machine['torch']}, {machine['torch_threads']} threads, MKLDNN {machine['mkldnn']}.",
        "",
        f"Default input: {machine['audio_devices']['default_input'].get('name', 'unavailable')}, "
        f"channels {machine['audio_devices']['default_input'].get('Input Channels', '—')}, "
        f"current sample rate {machine['audio_devices']['default_input'].get('Current SampleRate', '—')}. "
        f"Default output: {machine['audio_devices']['default_output'].get('name', 'unavailable')}, "
        f"channels {machine['audio_devices']['default_output'].get('Output Channels', '—')}, "
        f"current sample rate {machine['audio_devices']['default_output'].get('Current SampleRate', '—')}.",
        "",
        "## What stayed fixed",
        "",
        f"Parameter count {report['parameter_count']}. Dialogue SHA-256 `{report['hashes']['microduplex/dialogue_d1.py']}`. "
        f"Adapter SHA-256 `{report['hashes']['microduplex/encodec_stream.py']}`. "
        f"Checkpoint SHA-256 `{report['hashes']['checkpoint']}`. "
        f"Historical MD-005, MD-006, and MD-007 files were unchanged: {report['historical_unchanged']}. "
        f"Frozen code hashes matched before and after the run: {report['frozen_unchanged']}.",
        "",
        f"The dialogue step is the MD-007 `stack` path. `GroupedAttention.forward` still contains `repeat_interleave`: {report['baseline_attention_unchanged']}.",
        "",
        f"Neural package used for the budget is the measured checkpoint file, {report['checkpoint_bytes']} bytes, plus the existing MD-005 int8 dialogue estimate of {INT8_DIALOGUE_BYTES} bytes. "
        f"Sum {report['package_bytes']} bytes. Limit {PACKAGE_LIMIT} bytes. This process holds FP32 weights. That RSS figure is not the download package.",
        "",
        "## Clocks, kept separate",
        "",
        f"Algorithmic priming is {report['synthetic']['algorithmic_priming_ms']:.3f} ms. That is 2240 samples at 24 kHz, before any companion frame can be produced.",
        "",
        f"One codec hop is {report['synthetic']['frame_hop_ms']:.3f} ms. The deadline for one complete frame of computation is the same number.",
        "",
        f"The AudioQueue path allocates {DEVICE_BUFFERS} buffers of one hop. Each buffer is {report['synthetic']['device_buffer_ms']:.3f} ms at 24 kHz. "
        "Those buffers are device delay. They are not added into the compute figures below.",
        "",
        "## Partial tail",
        "",
        f"A {tail['fragment_samples']}-sample fragment produced {tail['frames_emitted']} frames. "
        f"Pending samples after flush: {tail['pending_samples']}. Accounted: {tail['accounted']}. "
        "The fragment is still pending. This blocker is unsolved.",
        "",
        "## Synthetic frame time",
        "",
        "Each measured row is one hop after the priming burst and after 20 discarded warmup hops. "
        "Encode time for a hop is the streaming-encoder call. Temporal and depth times come from the stack step. "
        "Decode time is one EnCodec frame. Complete time is the sum of those four. It is not the device buffer.",
        "",
        "| Window | p50 | p90 | p95 | p99 | Mean |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        _stats_row("Short context encode", short["encode_ms"]),
        _stats_row("Short context temporal", short["temporal_ms"]),
        _stats_row("Short context depth", short["depth_ms"]),
        _stats_row("Short context decode", short["decode_ms"]),
        _stats_row("Short context complete", short["complete_ms"]),
        _stats_row(f"Cache {full.get('cache_frames_last', 0)} encode", full["encode_ms"]),
        _stats_row(f"Cache {full.get('cache_frames_last', 0)} temporal", full["temporal_ms"]),
        _stats_row(f"Cache {full.get('cache_frames_last', 0)} depth", full["depth_ms"]),
        _stats_row(f"Cache {full.get('cache_frames_last', 0)} decode", full["decode_ms"]),
        _stats_row(f"Cache {full.get('cache_frames_last', 0)} complete", full["complete_ms"]),
        "",
        f"Short-context real-time factor { _fmt(short['real_time_factor'], 3) } over {short['frames']} frames, ending at cache {short.get('cache_frames_last')}. "
        f"Filled-cache real-time factor { _fmt(full['real_time_factor'], 3) } over {full['frames']} frames, ending at cache {full.get('cache_frames_last')}. "
        f"Prime-burst compute, with all 2240 samples already in memory, was {_fmt(report['synthetic']['prime_burst_compute_ms'])} ms "
        f"and emitted {report['synthetic']['prime_burst_frames']} frames. "
        f"One-frame decode p50 at cache {full.get('cache_frames_last')} is {_fmt(full['decode_ms']['p50'])} ms.",
        "",
        "## Live device",
        "",
    ]
    probe = report["probe"]
    if not probe.get("opened"):
        lines.append(f"The device did not open. {probe.get('error', '')}")
    else:
        lines.extend(
            [
                f"AudioQueue opened at {probe['device_rate']} Hz. Python rate conversion: {probe['rate_conversion']}. "
                f"Input callbacks {probe['input_callbacks']}. Output callbacks {probe['output_callbacks']}. "
                f"Quiet RMS {_fmt(probe['quiet_rms'], 5)}, peak {_fmt(probe['quiet_peak'], 5)}. "
                f"RMS while the 440 Hz tone played {_fmt(probe['heard_rms'], 5)}, peak {_fmt(probe['heard_peak'], 5)}. "
                f"Input was non-silent: {probe['non_silent_input']}. Output callbacks ran: {probe['output_callbacks_ran']}.",
                "",
                f"Short live capture requested {live.get('seconds_requested')} s and ran { _fmt(live.get('wall_seconds')) } s. "
                f"Frames {live.get('frames')}. Captured audio { _fmt(live.get('captured_audio_seconds')) } s. "
                f"Dropped input chunks {live.get('dropped_input_chunks')}. Duplicated input chunks {live.get('duplicated_input_chunks')}. "
                f"Device input gaps {live.get('device_input_gaps')}. Output underruns {live.get('output_underruns')}. "
                f"Max input queue {live.get('max_input_queue')}. Max output queue {live.get('max_output_queue')}. "
                f"Pending samples {live.get('pending_samples')}. Accounted {live.get('pending_accounted')}. "
                f"Held odd device samples {live.get('held_device_samples')}.",
                "",
                f"Time from the first captured sample to the first queued companion audio: {_fmt(live.get('first_audio_from_first_input_ms'))} ms. "
                "That interval includes waiting until 2240 samples have arrived. "
                f"Compute from the moment those samples were available until the first companion frame was queued: {_fmt(live.get('prime_burst_compute_ms'))} ms. "
                "That compute includes the priming encode plus the first dialogue step and the first decode. "
                "The 93.333 ms priming figure stays separate from both.",
                "",
            ]
        )
    stop = (live or {}).get("interrupt") or {}
    if stop:
        lines.extend(
            [
                f"Software stop cleared queued playback in {_fmt(stop.get('software_clear_ms'), 3)} ms and dropped "
                f"{stop.get('playback_samples_dropped')} playback samples plus {stop.get('device_queue_samples_dropped')} samples still in the output queue. "
                f"Cache frames after the stop: {stop.get('cache_frames_after')}. Frame index: {stop.get('frame_index_after')}. "
                f"{DEVICE_BUFFERS} AudioQueue buffers of {_fmt(stop.get('device_buffer_ms'), 3)} ms can still be playing. That remainder was not measured with a microphone.",
                "",
            ]
        )
    lines.extend(
        [
            "## Duplex controls",
            "",
            "The seven situations were exercised on the control path. The weights are the untrained initializer, so activity and turn values are not backchannels or turn-taking.",
            "",
            f"User audio while the companion playback was empty produced {duplex['user_while_companion_silent_frames']} frames, and companion audio was generated: {duplex['companion_audio_generated']}. "
            f"A silent user stretch produced {duplex['user_silence_frames']} frames. "
            f"Both code tensors are present on a step: {duplex['both_code_streams_present_in_step']}. "
            f"An interrupt dropped {duplex['interrupt_dropped_samples']} unplayed samples in {_fmt(duplex['interrupt_clear_ms'], 3)} ms. "
            f"Cache frames stayed {duplex['cache_frames_before_interrupt']} and the frame index was unchanged: {duplex['frame_index_unchanged_by_interrupt']}. "
            f"Recovery produced {duplex['recovery_frames']} frames. Two further interrupts ran, then {duplex['frames_after_repeated_interrupts']} more frames. "
            f"Pending samples after the partial fragment: {duplex['pending_after_partial']}.",
            "",
            f"Codebook steps {duplex['heads']['codebook_steps']}. Codes in 0..1023: {duplex['heads']['codes_in_range']}. "
            f"User activity shape {duplex['heads']['user_activity_shape']}. Companion activity shape {duplex['heads']['companion_activity_shape']}. "
            f"Turn mode shape {duplex['heads']['turn_mode_shape']}.",
            "",
            f"Semantic backchannel: {duplex['semantic_backchannel']}. Semantic turn-taking: {duplex['semantic_turn_taking']}. {duplex['reason']}",
            "",
            "Two streams in one step are not a full-duplex result.",
            "",
            "## Memory and latency trend",
            "",
            f"Requested wall time {report['trend_seconds']} s. Source: {report['trend_source']}.",
            report.get("stopped_reason", ""),
            "",
        ]
    )
    if not trend:
        lines.append("No trend samples were recorded.")
    else:
        lines.extend(
            [
                f"Samples: {len(trend)}. Span {trend[0]['t_s']} s to {trend[-1]['t_s']} s. "
                f"RSS from {trend[0]['rss_bytes']} to {trend[-1]['rss_bytes']} bytes. Peak sampled RSS {report['peak_rss_bytes']} bytes. "
                f"`ru_maxrss` {report['ru_maxrss_bytes']} bytes. "
                f"Complete-frame p50 moved from {_fmt(trend[0]['complete_p50_ms'])} ms to {_fmt(trend[-1]['complete_p50_ms'])} ms. "
                f"Pending samples at the end: {trend[-1]['pending_samples']}. "
                f"Dropped input chunks at the end: {trend[-1]['dropped_input_chunks']}.",
                "",
                "| t (s) | RSS bytes | CPU % of one core | frames | cache | pending | input queue | dropped input | underruns | complete p50 | complete p95 |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        shown = {0, len(trend) // 6, len(trend) // 3, len(trend) // 2, 2 * len(trend) // 3, 5 * len(trend) // 6, len(trend) - 1}
        for index in sorted(shown):
            point = trend[index]
            lines.append(
                f"| {point['t_s']} | {point['rss_bytes']} | {point['cpu_percent_of_one_core']} | {point['frames']} | "
                f"{point['cache_frames']} | {point['pending_samples']} | {point['input_queue']} | {point['dropped_input_chunks']} | "
                f"{point['output_underruns']} | {_fmt(point['complete_p50_ms'])} | {_fmt(point['complete_p95_ms'])} |"
            )
    lines.extend(
        [
            "",
            "Output underruns mean the speaker callback played silence because the companion queue was empty. Playback was not click-free when that count is above zero.",
            "",
            f"Generated {report['generated_at']}. Git HEAD `{report['git_head']}`.",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def _verdict(report: dict) -> tuple[str, str]:
    if report["parameter_count"] != EXPECTED_PARAMETERS or not report["hashes_ok"]:
        return (
            "PIPELINE_INTEGRATION_BLOCKED",
            "The frozen parameter count or a locked hash did not match, so the live numbers are not a test of the required pipeline.",
        )
    probe = report["probe"]
    live = report["live"]
    hardware_ok = bool(probe.get("opened") and probe.get("non_silent_input") and probe.get("output_callbacks_ran") and live.get("opened") and live.get("frames", 0) > 0)
    if not hardware_ok:
        return (
            "AUDIO_HARDWARE_BLOCKED",
            "The microphone or speaker did not produce a usable capture and playback callback. No live success was substituted.",
        )
    full_stats = report["synthetic"]["full_context"]
    full = full_stats["complete_ms"]
    p50 = full.get("p50") or 0.0
    rtf = full_stats.get("real_time_factor") or 0.0
    cache_last = full_stats.get("cache_frames_last")
    reasons = []
    if p50 > FRAME_MS:
        reasons.append(f"cache-{cache_last} complete-frame p50 is {p50:.2f} ms, past the {FRAME_MS:.3f} ms hop")
    if rtf > 1.0:
        reasons.append(f"cache-{cache_last} real-time factor is {rtf:.2f}")
    if not report["synthetic"]["partial_tail"]["solved"]:
        reasons.append("the final partial hop stays pending")
    if report["live"].get("output_underruns", 0) > 0:
        reasons.append(f"the speaker callback underran {report['live']['output_underruns']} times")
    reasons.append("untrained weights do not demonstrate backchannels or turn-taking")
    return "MAC_REALTIME_FAIL", "Live audio ran. " + "; ".join(reasons) + "."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trend-seconds", type=float, default=1800.0)
    parser.add_argument("--measure-frames", type=int, default=200)
    parser.add_argument("--fill-context", type=int, default=1200)
    parser.add_argument("--live-seconds", type=float, default=2.0)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    before = hash_set()
    machine = machine_audit()
    print("audit done", machine["model"], machine["python_machine"], "translated", machine["process_translated"], flush=True)
    codec = load_frozen_codec()
    pipeline = MacSpeechPipeline(codec=codec, dialogue=DialogueRuntime())
    parameter_count = sum(parameter.numel() for parameter in pipeline.dialogue.model.parameters())
    left = DialogueRuntime()
    right = DialogueRuntime()
    user = torch.arange(8).view(1, 8)
    deterministic = True
    for _ in range(3):
        deterministic = deterministic and torch.equal(left.step(user).codes, right.step(user).codes)
        user = (user + 3) % 1024
    print("synthetic start", flush=True)
    synth = synthetic(pipeline, args.measure_frames, args.fill_context)
    duplex = pipeline.exercise_duplex()
    print("probe start", flush=True)
    probe = probe_devices(1.0)
    print("probe", probe.get("opened"), probe.get("device_rate"), probe.get("non_silent_input"), flush=True)
    live = {"opened": False}
    trend_source = {"opened": False, "trend": []}
    if probe.get("opened") and probe.get("non_silent_input") and probe.get("output_callbacks_ran"):
        print("live start", flush=True)
        live = live_session(pipeline, args.live_seconds, interrupt_at=min(1.0, args.live_seconds / 2.0), sample_every=None)
        print("trend start", args.trend_seconds, flush=True)
        try:
            trend_source = live_session(
                pipeline,
                args.trend_seconds,
                interrupt_at=None,
                sample_every=15.0 if args.trend_seconds >= 15.0 else None,
            )
        except Exception as exc:
            saved = ROOT / "reports" / "md008a_trend_checkpoint.json"
            restored = json.loads(saved.read_text()) if saved.exists() else []
            trend_source = {"opened": True, "trend": restored, "error": repr(exc)}
            print("trend failed", exc, flush=True)
    else:
        print("hardware blocked, synthetic trend", flush=True)
        pipeline.reset()
        started = time.perf_counter()
        cpu_mark = _cpu_seconds()
        trend = []
        next_sample = started
        while time.perf_counter() - started < args.trend_seconds:
            pipeline.process_user_audio(_tone(HOP, 180.0, 0.02, phase=pipeline.counters.frames * HOP))
            if args.trend_seconds >= 15.0 and time.perf_counter() >= next_sample:
                elapsed = time.perf_counter() - started
                recent = [record.complete_ms for record in pipeline.counters.records[-200:]]
                trend.append(
                    {
                        "t_s": round(elapsed, 1),
                        "rss_bytes": _rss_bytes(),
                        "cpu_percent_of_one_core": round((_cpu_seconds() - cpu_mark) / max(elapsed, 1e-6) * 100.0, 1),
                        "frames": pipeline.counters.frames,
                        "cache_frames": pipeline.counters.records[-1].cache_frames if pipeline.counters.records else 0,
                        "pending_samples": pipeline.encoder.pending(),
                        "input_queue": 0,
                        "output_queue": 0,
                        "playback_chunks": pipeline.playback.depth(),
                        "dropped_input_chunks": 0,
                        "output_underruns": 0,
                        "duplicated_input_chunks": 0,
                        "device_input_gaps": 0,
                        "complete_p50_ms": _percentile(recent, 50),
                        "complete_p95_ms": _percentile(recent, 95),
                        "source": "synthetic_fallback",
                    }
                )
                next_sample = time.perf_counter() + 15.0
                _trim_records(pipeline)
                print(f"synthetic trend t={elapsed:.0f}s", flush=True)
        trend_source = {"opened": False, "trend": trend, "source": "synthetic_fallback"}
    after = hash_set()
    historical_unchanged = all(before[name] == after[name] for name in HISTORICAL)
    frozen_unchanged = all(before[name] == after[name] for name in (*FROZEN_CODE, "checkpoint"))
    hashes_ok = (
        before["checkpoint"] == EXPECTED_CHECKPOINT
        and before["microduplex/encodec_stream.py"] == EXPECTED_ADAPTER
        and before["microduplex/dialogue_d1.py"] == EXPECTED_DIALOGUE
        and historical_unchanged
        and frozen_unchanged
    )
    checkpoint_bytes = CHECKPOINT.stat().st_size
    report = {
        "milestone": "MD-008A",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "machine": machine,
        "parameter_count": parameter_count,
        "deterministic_codes": deterministic,
        "baseline_attention_unchanged": "repeat_interleave" in inspect.getsource(GroupedAttention.forward),
        "dialogue_mode": "stack",
        "checkpoint_bytes": checkpoint_bytes,
        "int8_dialogue_bytes": INT8_DIALOGUE_BYTES,
        "package_bytes": checkpoint_bytes + INT8_DIALOGUE_BYTES,
        "package_within_limit": checkpoint_bytes + INT8_DIALOGUE_BYTES < PACKAGE_LIMIT,
        "hashes": before,
        "hashes_ok": hashes_ok,
        "historical_unchanged": historical_unchanged,
        "frozen_unchanged": frozen_unchanged,
        "synthetic": synth,
        "duplex": duplex,
        "probe": probe,
        "live": {key: value for key, value in live.items() if key != "trend"},
        "trend_seconds": args.trend_seconds,
        "trend": trend_source.get("trend", []),
        "trend_source": "live_device" if trend_source.get("opened") else trend_source.get("source", "none"),
        "peak_rss_bytes": max([point["rss_bytes"] for point in trend_source.get("trend", [])] or [0]),
        "ru_maxrss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "android_ios_unverified": True,
        "trained": False,
    }
    verdict, reason = _verdict(report)
    report["verdict"] = verdict
    report["verdict_reason"] = reason
    reports = ROOT / "reports"
    docs = ROOT / "docs"
    reports.mkdir(exist_ok=True)
    (reports / "md008a_mac_realtime.json").write_text(json.dumps(report, indent=2) + "\n")
    text = _markdown(report)
    (reports / "md008a_mac_realtime.md").write_text(text)
    (docs / "MD008A_MAC_REALTIME_TEST.md").write_text(text)
    checkpoint = reports / "md008a_trend_checkpoint.json"
    if checkpoint.exists():
        checkpoint.unlink()
    print(verdict, flush=True)


if __name__ == "__main__":
    main()
