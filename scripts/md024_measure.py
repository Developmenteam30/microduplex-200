"""MD-024 exchange-quantum measurements.

Synthetic audio is deterministic. Microphone samples used for the coarse
loopback are discarded. Nothing is uploaded and nothing is trained.
"""

from __future__ import annotations

import argparse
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

import numpy as np
import torch

from microduplex.mac_audio import AudioHardwareError, MacAudioDevice  # noqa: E402
from microduplex.md020_candidate import UntrainedCandidate  # noqa: E402
from microduplex.md023_integrity import frozen_report, package_report, weight_fingerprint  # noqa: E402
from microduplex.md023_pipeline import (  # noqa: E402
    NeuralStream,
    counter_delta,
    current_cpu_percent,
    current_rss_bytes,
    read_device_counters,
)
from microduplex.md023_tokens import FRAME_DEADLINE_MS, HOP  # noqa: E402
from microduplex.md024_quantum import (  # noqa: E402
    QUANTA,
    codec_quantum,
    deterministic_audio,
    model_quantum,
    sliding_cache_report,
)
from microduplex.project_gate import project_status  # noqa: E402
from microduplex.training_gate import evaluate  # noqa: E402

REPORT = ROOT / "reports" / "md024_exchange_quantum_results.json"


def _machine() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
    except (subprocess.CalledProcessError, OSError):
        return platform.machine()


def _save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _historical_underruns() -> dict:
    path = ROOT / "reports" / "md023_streaming_results.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    window = report["sustain_30min_request"]
    return {
        "source_file": "reports/md023_streaming_results.json",
        "source_section": "sustain_30min_request",
        "counter_name": "output_underruns",
        "counter_source": "MacAudioDevice.output_underruns",
        "snapshot_key": "underruns",
        "snapshot_value": window["underruns"],
        "snapshot_session_seconds": window["session_seconds"],
        "later_key": "output_underruns",
        "later_value": window["output_underruns"],
        "later_elapsed_seconds": window["elapsed_seconds"],
        "delta": window["output_underruns"] - window["underruns"],
        "narrative_used": window["output_underruns"],
        "explanation": (
            "Both numbers are the same counter. underruns was copied inside NeuralStream.snapshot() "
            "while the device was still running. output_underruns was read after stream.stop(). "
            "AudioQueue callbacks continued during the worker join, so the later read is larger. "
            "The historical file was not rewritten."
        ),
    }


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


def _pace(stream: NeuralStream, frames: int, quantum: int, cancel_at: float | None) -> int:
    usable = (frames // quantum) * quantum
    pattern = deterministic_audio(16)
    audio = np.tile(pattern, int(np.ceil(usable / 16.0)))[: usable * HOP]
    interval = HOP / 24000.0
    started = time.perf_counter()
    nxt = started
    cancelled = False
    for index in range(usable):
        now = time.perf_counter()
        if cancel_at is not None and not cancelled and now - started >= cancel_at:
            stream.request_cancel()
            cancelled = True
        stream.push_samples(audio[index * HOP : (index + 1) * HOP], time.perf_counter())
        nxt += interval
        delay = nxt - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
    return usable


def _watch(stream: NeuralStream, seconds: float, samples: list[float], peaks: dict) -> None:
    end = time.perf_counter() + seconds
    next_cpu = time.perf_counter()
    while time.perf_counter() < end:
        peaks["frames"] = max(peaks["frames"], stream.frame_q.depth())
        peaks["inference"] = max(peaks["inference"], stream.infer_q.depth())
        peaks["decode"] = max(peaks["decode"], stream.decode_q.depth())
        peaks["playback"] = max(peaks["playback"], stream.play_q.depth())
        if time.perf_counter() >= next_cpu:
            cpu = current_cpu_percent()
            if cpu is not None:
                samples.append(cpu)
            next_cpu += 1.0
        time.sleep(0.05)


def _open_output():
    device = MacAudioDevice(output_buffer_ms=13.333)
    device.start()
    stop = threading.Event()

    def drain() -> None:
        while not stop.is_set():
            chunk = device.read(0.05)
            if chunk is not None:
                del chunk

    thread = threading.Thread(target=drain, name="md024-discard-mic", daemon=True)
    thread.start()
    return device, stop, thread


def _run_pipeline(candidate, codec, quantum: int, seconds: float, device, cancel_at: float | None) -> dict:
    stream = NeuralStream(candidate, device=device, max_context=150, frame_limit=32, infer_limit=32, decode_limit=32, play_limit=32)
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
    frames = int(seconds * 75)
    watcher = threading.Thread(target=_watch, args=(stream, seconds + 0.2, cpus, peaks), daemon=True)
    watcher.start()
    submitted = _pace(stream, frames, quantum, cancel_at)
    stream.flush_partial = True
    elapsed = time.perf_counter() - started
    idle = stream.wait_until_idle(1.0)
    snap = stream.snapshot()
    stream.stop()
    watcher.join(timeout=1.0)
    after = read_device_counters(device, "after_stream_stop")
    window = counter_delta(counters_start, snap["audio_counters"])
    played = int(snap["played"])
    rate = None if elapsed <= 0 else played / elapsed
    underrun_delta = next(row["delta"] for row in window if row["name"] == "output_underruns")
    sustained = bool(
        device is not None
        and rate is not None
        and rate >= 75.0
        and snap["dropped_frames"] == 0
        and underrun_delta == 0
        and snap["playback_drops"] == 0
        and idle
    )
    return {
        "quantum": quantum,
        "submitted_frames": submitted,
        "elapsed_seconds": elapsed,
        "idle_within_1s": idle,
        "played_frames": played,
        "played_samples": snap["played_samples"],
        "played_frames_per_second": rate,
        "encoded_frames": snap["encoded_frames"],
        "validated_outputs": snap["validated_outputs"],
        "dropped_frames": snap["dropped_frames"],
        "playback_drops": snap["playback_drops"],
        "incomplete_quantum_drops": snap["incomplete_quantum_drops"],
        "duplicate_played": snap["duplicate_played"],
        "missing_frame_gaps": snap["missing_frame_gaps"],
        "non_hop_audio": snap["non_hop_audio"],
        "deadline_misses": snap["deadline_misses"],
        "cancelled": snap["cancelled"],
        "stale_rejected": snap["stale_rejected"],
        "queue_max_during_window": peaks,
        "queue_depths_at_snapshot": snap["queue_depths"],
        "queue_limits": snap["queue_limits"],
        "queues_bounded": all(snap["queue_depths"][name] <= snap["queue_limits"][name] for name in snap["queue_depths"]),
        "counter_delta": window,
        "counter_delta_including_shutdown": counter_delta(counters_start, after),
        "latency": snap["latency"],
        "playback_ring_to_callback": snap["playback_ring_to_callback"],
        "first_output_callback_after_interrupt_ms": snap["first_output_callback_after_interrupt_ms"],
        "last_interrupt": snap["last_interrupt"],
        "input_to_playback_ring_enqueue_is_acoustic": False,
        "acoustic_output_latency_ms": None,
        "acoustic_interruption_tail_ms": None,
        "rss_before": rss_before,
        "rss_after": current_rss_bytes(),
        "cpu_percent": {"n": len(cpus), "p50": _median(cpus), "max": max(cpus) if cpus else None, "samples_are_milliseconds": False},
        "sustains_75_fps": sustained,
        "errors": snap["errors"],
    }


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _acoustic() -> dict:
    requirements = (
        "Built-in microphone and speaker on this Mac. The microphone has to hear the speaker. "
        "Room, air path, and hardware buffers are not separated. Samples are read only to score energy and are then discarded."
    )
    result = {
        "status": "UNAVAILABLE",
        "requirements": requirements,
        "hardware": _machine(),
        "acoustic_output_latency_ms": None,
        "acoustic_interruption_tail_ms": None,
        "calibrated": False,
        "method": None,
    }
    device = None
    try:
        device = MacAudioDevice(output_buffer_ms=13.333)
        device.start()
    except (AudioHardwareError, OSError, RuntimeError) as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
        return result

    def collect(duration: float) -> list[tuple[float, float]]:
        levels = []
        end = time.perf_counter() + duration
        while time.perf_counter() < end:
            chunk = device.read(0.05)
            if chunk is None:
                continue
            audio = np.asarray(chunk.samples, dtype=np.float32).reshape(-1)
            if audio.size == 0:
                continue
            levels.append((time.perf_counter(), float(np.sqrt(np.mean(np.square(audio))))))
            del audio
        return levels

    try:
        silence = collect(0.25)
        silence_rms = float(np.median([level for _stamp, level in silence])) if silence else None
        tone_started = time.perf_counter()
        device.start_continuous_tone(440.0, 0.2)
        heard = collect(0.35)
        interrupted = time.perf_counter()
        device.interrupt_output()
        time.sleep(0.08)
        tail = collect(0.4)
        tone_rms = float(np.median([level for _stamp, level in heard])) if heard else None
        result["silence_rms"] = silence_rms
        result["tone_rms"] = tone_rms
        result["first_output_callback_after_interrupt_ms"] = device.first_callback_after_interrupt_ms
        result["first_output_callback_is_acoustic"] = False
        result["interrupt_api"] = device.last_interrupt
        if silence_rms is None or tone_rms is None or tone_rms < max(0.01, silence_rms * 2.0):
            result["reason"] = "The microphone did not show a clear rise while the tone played."
            return result
        rise = next((stamp for stamp, level in heard if level >= silence_rms * 2.0), None)
        fall = next((stamp for stamp, level in tail if level <= (silence_rms + tone_rms) / 2.0), None)
        result["status"] = "COARSE_BUILTIN_LOOPBACK"
        result["method"] = "built-in microphone RMS rise and fall around a local 440 Hz tone"
        result["calibrated"] = False
        result["acoustic_output_latency_ms"] = None if rise is None else (rise - tone_started) * 1000.0
        result["acoustic_interruption_tail_ms"] = None if fall is None else (fall - interrupted) * 1000.0
        result["reason"] = "Coarse same-machine loopback. It is not a calibrated acoustic lab measurement."
        return result
    finally:
        if device is not None:
            device.close()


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


def _verdict(rows: list[dict]) -> dict:
    if len(rows) != len(QUANTA) or any(row.get("clean") is None or row.get("codec") is None or row.get("model") is None for row in rows):
        return {"final": "EXPERIMENT_INCOMPLETE", "sustains_75_fps": False, "reason": "A quantum row is missing codec, model, or pipeline data."}
    baseline = rows[0]
    encode_rates = [row["codec"]["encode_frames_per_second"] for row in rows]
    if any(rate is None for rate in encode_rates):
        return {"final": "EXPERIMENT_INCOMPLETE", "sustains_75_fps": False, "reason": "Encode throughput was not measured."}
    best_encode = max(rows, key=lambda row: row["codec"]["encode_frames_per_second"])
    encode_gain = best_encode["codec"]["encode_frames_per_second"] / baseline["codec"]["encode_frames_per_second"]
    first_baseline = (baseline["clean"]["latency"].get("first_output_frame_ms") or {}).get("p50_ms")
    first_best = (best_encode["clean"]["latency"].get("first_output_frame_ms") or {}).get("p50_ms")
    latency_worse = first_baseline is not None and first_best is not None and first_best > first_baseline * 1.10
    algorithmic_hold = best_encode["quantum"] > 1
    sustains = any(row["clean"]["sustains_75_fps"] for row in rows)
    if sustains and encode_gain >= 1.15 and not latency_worse and not algorithmic_hold:
        final = "EXCHANGE_QUANTUM_IMPROVES_THROUGHPUT"
    elif encode_gain >= 1.15 and (latency_worse or algorithmic_hold):
        final = "THROUGHPUT_IMPROVES_WITH_LATENCY_TRADEOFF"
    elif not sustains:
        final = "PIPELINE_STILL_NOT_REALTIME"
    else:
        final = "NO_MATERIAL_THROUGHPUT_IMPROVEMENT"
    return {
        "final": final,
        "sustains_75_fps": sustains,
        "encode_gain_vs_q1": encode_gain,
        "best_encode_quantum": best_encode["quantum"],
        "material_gain_threshold": 1.15,
        "first_frame_latency_worse": latency_worse or algorithmic_hold,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--codec-repeats", type=int, default=8)
    parser.add_argument("--skip-live", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-acoustic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    candidate = UntrainedCandidate()
    fingerprint = weight_fingerprint(candidate.model)
    payload: dict = {
        "milestone": "MD-024",
        "stamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": _machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "device": "cpu",
        "precision": "float32",
        "mps_used": False,
        "input": "deterministic 440 Hz sine at amplitude 0.05, 24 kHz",
        "frame_deadline_ms": FRAME_DEADLINE_MS,
        "deadline_rule": "A multi-frame batch is not compared with the single-frame deadline. Per-frame amortized time and time-to-first-frame are reported separately.",
        "quanta": list(QUANTA),
        "pipeline_seconds": args.seconds,
        "pipeline_repetitions": args.repeats,
        "codec_repeats": args.codec_repeats,
        "warmup_codec_batches": 2,
        "warmup_model_steps": 32,
        "historical_underruns": _historical_underruns(),
        "governance_before": _governance(candidate),
        "integrity_before": frozen_report(),
        "package_before": package_report(candidate.model),
        "weight_fingerprint_before": fingerprint,
        "parameters": candidate.parameters,
        "optimizer_steps": candidate.optimizer_steps,
    }
    _save(args.out, payload)
    print("sliding cache", flush=True)
    payload["context_sliding"] = {
        "150": sliding_cache_report(candidate.model, 150, 301, [150, 151, 300, 301]),
        "600": sliding_cache_report(candidate.model, 600, 601, [600, 601]),
        "1200": sliding_cache_report(candidate.model, 1200, 1201, [1200, 1201]),
    }
    _save(args.out, payload)
    from microduplex.live_pipeline import load_frozen_codec

    codec = load_frozen_codec()
    rows = []
    device = None
    drain_stop = None
    drain_thread = None
    if not args.skip_live:
        try:
            device, drain_stop, drain_thread = _open_output()
            payload["audio_device"] = {"opened": True, "rate": device.device_rate, "conversion": device.rate_conversion, "buffer_ms": device.output_buffer_ms}
        except (AudioHardwareError, OSError, RuntimeError) as exc:
            payload["audio_device"] = {"opened": False, "reason": f"{type(exc).__name__}: {exc}"}
            device = None
    else:
        payload["audio_device"] = {"opened": False, "reason": "skip-live"}
    _save(args.out, payload)
    try:
        for quantum in QUANTA:
            print(f"quantum {quantum}", flush=True)
            codec_row = codec_quantum(codec, quantum, args.codec_repeats, 2)
            model_row = model_quantum(candidate.model, quantum, args.codec_repeats, 32, 150)
            clean = _run_pipeline(candidate, codec, quantum, args.seconds, device, None)
            interrupted = _run_pipeline(candidate, codec, quantum, args.seconds, device, 1.0)
            rows.append({"quantum": quantum, "audio_ms": {1: 13.333, 2: 26.667, 4: 53.333, 8: 106.667, 16: 213.333}[quantum], "codec": codec_row, "model": model_row, "clean": clean, "interrupted": interrupted})
            payload["quanta_results"] = rows
            _save(args.out, payload)
    finally:
        if drain_stop is not None:
            drain_stop.set()
        if drain_thread is not None:
            drain_thread.join(timeout=1.0)
        if device is not None:
            device.close()
    payload["acoustic_loopback"] = {"status": "UNAVAILABLE", "acoustic_output_latency_ms": None, "acoustic_interruption_tail_ms": None, "reason": "skipped"} if args.skip_acoustic else _acoustic()
    candidate.model.set_max_context(1200)
    payload["integrity_after"] = frozen_report()
    payload["package_after"] = package_report(candidate.model)
    payload["weight_fingerprint_after"] = weight_fingerprint(candidate.model)
    payload["weights_unchanged"] = payload["weight_fingerprint_after"] == fingerprint
    payload["governance_after"] = _governance(candidate)
    payload["verdict"] = _verdict(rows)
    payload["tests"] = {"skipped_by_flag": True} if args.skip_tests else _tests()
    _save(args.out, payload)
    print(payload["verdict"]["final"], flush=True)


if __name__ == "__main__":
    main()
