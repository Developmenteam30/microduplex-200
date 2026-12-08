"""MD-025 decoder scheduling measurements.

Microphone samples opened for playback are discarded. Nothing is trained or uploaded.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import subprocess
import sys
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from microduplex.mac_audio import AudioHardwareError  # noqa: E402
from microduplex.live_pipeline import load_frozen_codec  # noqa: E402
from microduplex.md020_candidate import UntrainedCandidate  # noqa: E402
from microduplex.md023_integrity import frozen_report, package_report, weight_fingerprint  # noqa: E402
from microduplex.md023_pipeline import (  # noqa: E402
    NeuralStream,
    counter_delta,
    current_cpu_percent,
    current_rss_bytes,
    read_device_counters,
)
from microduplex.md024_quantum import QUANTA  # noqa: E402
from microduplex.md025_decoder import (  # noqa: E402
    SCHEDULES,
    batch_timing,
    probe_independent_shell,
    probe_same_module_concurrency,
    stage_profile,
)
from microduplex.project_gate import project_status  # noqa: E402
from microduplex.training_gate import evaluate  # noqa: E402

REPORT = ROOT / "reports" / "md025_decoder_results.json"


def _md024():
    spec = importlib.util.spec_from_file_location("md024_measure", ROOT / "scripts" / "md024_measure.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _machine() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
    except (subprocess.CalledProcessError, OSError):
        return platform.machine()


def _save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _governance(candidate) -> dict:
    status = project_status()
    gate = evaluate(ROOT)
    return {
        "project_status": status["status"],
        "project_hold": status["project_hold"],
        "training_blocked": status["training_blocked"],
        "training_allowed": status["training_allowed"],
        "training_authorized": gate["training_authorized"],
        "real_training_executed": False,
        "optimizer_steps": candidate.optimizer_steps,
        "recruitment_allowed": status["recruitment_allowed"],
        "external_dataset_downloads_enabled": status["external_dataset_downloads_enabled"],
    }


def _historical() -> dict:
    path = ROOT / "reports" / "md024_exchange_quantum_results.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for row in report["quanta_results"]:
        rows.append(
            {
                "quantum": row["quantum"],
                "encode_frames_per_second": row["codec"]["encode_frames_per_second"],
                "decode_frames_per_second": row["codec"]["decode_frames_per_second"],
                "played_frames_per_second": row["clean"]["played_frames_per_second"],
                "codec_lock_p50_ms": (row["clean"]["latency"].get("codec_lock") or {}).get("p50_ms"),
                "codec_lock_hold_max_ms": (row["clean"]["latency"].get("codec_lock_hold") or {}).get("max_ms"),
            }
        )
    return {"source": "reports/md024_exchange_quantum_results.json", "verdict": report["verdict"]["final"], "rows": rows}


def _compact(stream_snap: dict, submitted: int, elapsed: float, peaks: dict, cpus: list[float], counters_start: dict, after: dict, idle: bool, device_open: bool) -> dict:
    window = counter_delta(counters_start, stream_snap["audio_counters"])
    underrun = next(row["delta"] for row in window if row["name"] == "output_underruns")
    rate = None if elapsed <= 0 else stream_snap["played"] / elapsed
    sustained = bool(device_open and rate is not None and rate >= 75.0 and stream_snap["dropped_frames"] == 0 and underrun == 0 and idle)
    return {
        "submitted_frames": submitted,
        "elapsed_seconds": elapsed,
        "played_frames": stream_snap["played"],
        "played_frames_per_second": rate,
        "encoded_frames": stream_snap["encoded_frames"],
        "dropped_frames": stream_snap["dropped_frames"],
        "playback_drops": stream_snap["playback_drops"],
        "duplicate_played": stream_snap["duplicate_played"],
        "missing_frame_gaps": stream_snap["missing_frame_gaps"],
        "non_hop_audio": stream_snap["non_hop_audio"],
        "deadline_misses": stream_snap["deadline_misses"],
        "cancelled": stream_snap["cancelled"],
        "stale_rejected": stream_snap["stale_rejected"],
        "queue_max_during_window": peaks,
        "queue_depths_at_snapshot": stream_snap["queue_depths"],
        "queue_limits": stream_snap["queue_limits"],
        "counter_delta": window,
        "counter_delta_including_shutdown": counter_delta(counters_start, after),
        "latency": stream_snap["latency"],
        "playback_ring_to_callback": stream_snap["playback_ring_to_callback"],
        "first_output_callback_after_interrupt_ms": stream_snap["first_output_callback_after_interrupt_ms"],
        "last_interrupt": stream_snap["last_interrupt"],
        "input_to_playback_ring_enqueue_is_acoustic": False,
        "acoustic_output_latency_ms": None,
        "acoustic_interruption_tail_ms": None,
        "idle_within_1s": idle,
        "sustains_75_fps": sustained,
        "cpu_percent": {"n": len(cpus), "p50": sorted(cpus)[len(cpus) // 2] if cpus else None, "max": max(cpus) if cpus else None, "samples_are_milliseconds": False},
        "errors": stream_snap["errors"],
        "schedule": stream_snap["schedule"],
        "batch_decode": stream_snap["batch_decode"],
    }


def _run(md024, candidate, codec, schedule: str, quantum: int, seconds: float, device, cancel_at: float | None, threads: int) -> dict:
    torch.set_num_threads(threads)
    stream = NeuralStream(candidate, device=device, max_context=150, frame_limit=32, infer_limit=32, decode_limit=32, play_limit=32)
    stream.schedule = schedule
    stream.batch_decode = False
    stream.load_codec(codec)
    stream.exchange_frames = quantum
    stream.capture_from_device = False
    stream.playback_enabled = True
    stream.energy_barge_in = False
    stream.experiment_status = "running"
    if device is not None:
        device.reset_counters()
    counters_start = read_device_counters(device, "after_reset_before_window")
    rss_before = current_rss_bytes()
    cpus: list[float] = []
    peaks = {"frames": 0, "inference": 0, "decode": 0, "playback": 0}
    stream.start()
    started = time.perf_counter()
    watcher = threading.Thread(target=md024._watch, args=(stream, seconds + 0.2, cpus, peaks), daemon=True)
    watcher.start()
    submitted = md024._pace(stream, int(seconds * 75), quantum, cancel_at)
    elapsed = time.perf_counter() - started
    stream.flush_partial = True
    idle = stream.wait_until_idle(1.0)
    snap = stream.snapshot()
    stream.stop()
    watcher.join(timeout=1.0)
    after = read_device_counters(device, "after_stream_stop")
    row = _compact(snap, submitted, elapsed, peaks, cpus, counters_start, after, idle, device is not None)
    row["threads"] = threads
    row["quantum"] = quantum
    row["rss_before"] = rss_before
    row["rss_after"] = current_rss_bytes()
    return row


def _sustain(md024, candidate, codec, schedule: str, quantum: int, seconds: float, device, threads: int) -> dict:
    torch.set_num_threads(threads)
    stream = NeuralStream(candidate, device=device, max_context=150, frame_limit=32, infer_limit=32, decode_limit=32, play_limit=32)
    stream.schedule = schedule
    stream.batch_decode = False
    stream.load_codec(codec)
    stream.exchange_frames = quantum
    stream.capture_from_device = False
    stream.playback_enabled = True
    stream.energy_barge_in = False
    stream.experiment_status = "running"
    if device is not None:
        device.reset_counters()
    counters_start = read_device_counters(device, "after_reset_before_window")
    rss_before = current_rss_bytes()
    cpus: list[float] = []
    rss_samples: list[int] = []
    peaks = {"frames": 0, "inference": 0, "decode": 0, "playback": 0}
    aborted = None
    stream.start()
    started = time.perf_counter()

    def watch() -> None:
        nonlocal aborted
        next_cpu = time.perf_counter()
        while time.perf_counter() - started < seconds + 0.2 and aborted is None:
            peaks["frames"] = max(peaks["frames"], stream.frame_q.depth())
            peaks["inference"] = max(peaks["inference"], stream.infer_q.depth())
            peaks["decode"] = max(peaks["decode"], stream.decode_q.depth())
            peaks["playback"] = max(peaks["playback"], stream.play_q.depth())
            if time.perf_counter() >= next_cpu:
                cpu = current_cpu_percent()
                if cpu is not None:
                    cpus.append(cpu)
                current = current_rss_bytes()
                if current is not None:
                    rss_samples.append(current)
                    if rss_before is not None and current - rss_before > 400_000_000:
                        aborted = "rss grew by more than 400 MB"
                next_cpu += 1.0
            time.sleep(0.05)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    usable = (int(seconds * 75) // quantum) * quantum
    pattern = md024.deterministic_audio(16)
    audio = md024.np.tile(pattern, int(md024.np.ceil(usable / 16.0)))[: usable * md024.HOP]
    interval = md024.HOP / 24000.0
    nxt = started
    submitted = 0
    for index in range(usable):
        if aborted is not None:
            break
        stream.push_samples(audio[index * md024.HOP : (index + 1) * md024.HOP], time.perf_counter())
        submitted += 1
        nxt += interval
        delay = nxt - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
    elapsed = time.perf_counter() - started
    stream.flush_partial = True
    idle = stream.wait_until_idle(1.0)
    snap = stream.snapshot()
    stream.stop()
    watcher.join(timeout=2.0)
    after = read_device_counters(device, "after_stream_stop")
    row = _compact(snap, submitted, elapsed, peaks, cpus, counters_start, after, idle, device is not None)
    row.update(
        {
            "threads": threads,
            "quantum": quantum,
            "requested_seconds": seconds,
            "aborted": aborted,
            "rss_before": rss_before,
            "rss_max": max(rss_samples) if rss_samples else None,
            "rss_growth": None if not rss_samples or rss_before is None else max(rss_samples) - rss_before,
        }
    )
    return row


def _tests() -> dict:
    started = time.perf_counter()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    return {
        "ran": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "passed": result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped),
        "seconds": time.perf_counter() - started,
        "failure_names": [item[0].id() for item in result.failures],
        "error_names": [item[0].id() for item in result.errors],
    }


def _steady_decode(payload: dict) -> dict:
    """Use the isolated neural p50 and the long-run per-frame decode p50.

    A four-repeat single-frame sample can land above 75 frames/second after the
    model is warm. That sample is recorded separately and is not the sustained rate.
    """
    neural = payload["stage_profile"]["stages_ms"]["neural_decode_ms"]["p50"]
    sustain = payload.get("sustain") if isinstance(payload.get("sustain"), dict) else {}
    sustain_p50 = ((sustain.get("latency") or {}).get("decode") or {}).get("p50_ms")
    short = payload["batch_sizes"][0]["sequential_frames_per_second"]
    isolated = None if not neural else 1000.0 / float(neural)
    sustained = None if not sustain_p50 else 1000.0 / float(sustain_p50)
    steady = [value for value in (isolated, sustained) if value is not None]
    return {
        "isolated_neural_p50_ms": neural,
        "isolated_frames_per_second": isolated,
        "sustained_decode_p50_ms": sustain_p50,
        "sustained_frames_per_second": sustained,
        "short_sample_q1_frames_per_second": short,
        "decode_frames_per_second": min(steady) if steady else short,
        "decode_reached_75": bool(steady) and min(steady) >= 75.0,
    }


def _verdict(strategies: list[dict], decode_fps: float | None, decode_reached_75: bool | None = None) -> dict:
    usable = [row for row in strategies if row.get("clean")]
    if not usable or decode_fps is None:
        return {"final": "EXPERIMENT_INCOMPLETE", "decode_reached_75": False, "pipeline_sustains_75": False}
    baseline = next(row for row in usable if row["schedule"] == "shared_lock")
    best = max(usable, key=lambda row: row["clean"]["played_frames_per_second"] or 0.0)
    base_rate = baseline["clean"]["played_frames_per_second"] or 0.0
    best_rate = best["clean"]["played_frames_per_second"] or 0.0
    sustains = any(row["clean"]["sustains_75_fps"] for row in usable)
    decode_75 = decode_fps >= 75.0 if decode_reached_75 is None else bool(decode_reached_75)
    gain = best_rate / base_rate if base_rate else 1.0
    underrun = lambda row: next(item["delta"] for item in row["clean"]["counter_delta"] if item["name"] == "output_underruns")
    continuity = underrun(best) < underrun(baseline) * 0.8 and gain < 1.15
    if decode_75 and sustains:
        final = "DECODER_OPTIMIZATION_IMPROVES_PIPELINE"
    elif gain >= 1.15 and not sustains:
        final = "CONCURRENCY_IMPROVES_THROUGHPUT_WITH_TRADEOFF"
    elif continuity and not sustains:
        final = "SCHEDULING_IMPROVES_CONTINUITY_ONLY"
    elif not decode_75:
        final = "DECODER_REMAINS_BOTTLENECK"
    else:
        final = "PIPELINE_STILL_NOT_REALTIME"
    return {
        "final": final,
        "best_schedule": best["schedule"],
        "best_played_frames_per_second": best_rate,
        "baseline_played_frames_per_second": base_rate,
        "gain_vs_shared_lock": gain,
        "decode_frames_per_second": decode_fps,
        "decode_reached_75": decode_75,
        "pipeline_sustains_75": sustains,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--sustain", type=float, default=600.0)
    parser.add_argument("--skip-sustain", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    md024 = _md024()
    candidate = UntrainedCandidate()
    fingerprint = weight_fingerprint(candidate.model)
    payload = {
        "milestone": "MD-025",
        "stamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": _machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads_baseline": 4,
        "device": "cpu",
        "precision": "float32",
        "mps_used": False,
        "historical_md024": _historical(),
        "governance_before": _governance(candidate),
        "integrity_before": frozen_report(),
        "package_before": package_report(candidate.model),
        "weight_fingerprint_before": fingerprint,
        "parameters": candidate.parameters,
        "optimizer_steps": candidate.optimizer_steps,
        "batch_decode_in_pipeline": False,
        "acoustic_output_latency_ms": None,
        "acoustic_interruption_tail_ms": None,
        "acoustic_status": "UNAVAILABLE",
    }
    _save(args.out, payload)
    codec = load_frozen_codec()
    print("profile", flush=True)
    payload["stage_profile"] = stage_profile(codec, 24)
    payload["same_module_concurrency"] = probe_same_module_concurrency(codec, 16)
    payload["independent_decoder"] = probe_independent_shell(codec, 16)
    payload["batch_sizes"] = [batch_timing(codec, quantum, 4) for quantum in QUANTA]
    _save(args.out, payload)
    device = None
    drain_stop = None
    drain_thread = None
    try:
        device, drain_stop, drain_thread = md024._open_output()
        payload["audio_device"] = {"opened": True, "rate": device.device_rate, "conversion": device.rate_conversion, "buffer_ms": device.output_buffer_ms}
    except (AudioHardwareError, OSError, RuntimeError) as exc:
        payload["audio_device"] = {"opened": False, "reason": f"{type(exc).__name__}: {exc}"}
    _save(args.out, payload)
    strategies = []
    try:
        for schedule in SCHEDULES:
            if schedule == "separate_locks" and not payload["same_module_concurrency"]["safe"]:
                strategies.append({"schedule": schedule, "skipped": True, "reason": "same-module overlap did not match the serial decoder"})
                payload["strategies"] = strategies
                _save(args.out, payload)
                continue
            print(schedule, flush=True)
            clean = _run(md024, candidate, codec, schedule, 8, args.seconds, device, None, 4)
            interrupted = _run(md024, candidate, codec, schedule, 8, args.seconds, device, 1.0, 4)
            strategies.append({"schedule": schedule, "quantum": 8, "threads": 4, "clean": clean, "interrupted": interrupted, "skipped": False})
            payload["strategies"] = strategies
            _save(args.out, payload)
        ranked = [row for row in strategies if row.get("clean")]
        best = max(ranked, key=lambda row: row["clean"]["played_frames_per_second"] or 0.0) if ranked else None
        payload["thread_sweep"] = []
        if best is not None:
            for threads in (1, 2):
                print(f"threads {threads}", flush=True)
                payload["thread_sweep"].append(_run(md024, candidate, codec, best["schedule"], 8, args.seconds, device, None, threads))
                _save(args.out, payload)
            if not args.skip_sustain and device is not None:
                print("sustain", best["schedule"], flush=True)
                payload["sustain"] = _sustain(md024, candidate, codec, best["schedule"], 8, args.sustain, device, 4)
            elif device is None:
                payload["sustain"] = {"status": "UNAVAILABLE", "reason": "audio device did not open"}
        _save(args.out, payload)
    finally:
        if drain_stop is not None:
            drain_stop.set()
        if drain_thread is not None:
            drain_thread.join(timeout=1.0)
        if device is not None:
            device.close()
    steady = _steady_decode(payload)
    decode_fps = steady["decode_frames_per_second"]
    payload["integrity_after"] = frozen_report()
    payload["package_after"] = package_report(candidate.model)
    payload["weight_fingerprint_after"] = weight_fingerprint(candidate.model)
    payload["weights_unchanged"] = payload["weight_fingerprint_after"] == fingerprint
    payload["governance_after"] = _governance(candidate)
    payload["verdict"] = _verdict(payload.get("strategies", []), decode_fps, steady["decode_reached_75"])
    payload["verdict"].update(steady)
    sustain = payload.get("sustain") if isinstance(payload.get("sustain"), dict) else {}
    payload["verdict"]["ten_minute_played_frames_per_second"] = sustain.get("played_frames_per_second")
    payload["verdict"]["basis"] = (
        "decode_reached_75 uses the isolated neural p50 and the long-run per-frame decode p50. "
        "The four-repeat Q1 sample is short_sample_q1_frames_per_second and is not the sustained rate. "
        "The strategy ranking uses the 3-second playback rate. The 10-minute rate is reported separately."
    )
    payload["tests"] = {"skipped_by_flag": True} if args.skip_tests else _tests()
    _save(args.out, payload)
    print(payload["verdict"]["final"], flush=True)


if __name__ == "__main__":
    main()
