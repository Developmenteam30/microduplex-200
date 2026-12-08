"""MD-023 measurements. Microphone samples are scored and discarded. Nothing is uploaded."""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from microduplex.candidate_c_config import configuration_hash  # noqa: E402
from microduplex.mac_audio import MODEL_RATE, AudioHardwareError, MacAudioDevice  # noqa: E402
from microduplex.md020_candidate import UntrainedCandidate  # noqa: E402
from microduplex.md021_io import IoSession, summarize  # noqa: E402
from microduplex.md023_infer import SUPPORTED_CONTEXTS, BlockCacheStep, architecture_facts, cache_matches_sequence, whole_sequence  # noqa: E402
from microduplex.md023_integrity import frozen_report, package_report, weight_fingerprint  # noqa: E402
from microduplex.md023_pipeline import NeuralStream, counter_delta, current_cpu_percent, current_rss_bytes, read_device_counters  # noqa: E402
from microduplex.md023_tokens import FRAME_DEADLINE_MS  # noqa: E402
from microduplex.project_gate import project_status  # noqa: E402
from microduplex.training_gate import evaluate  # noqa: E402

REPORT = ROOT / "reports" / "md023_streaming_results.json"


def _save(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _peak_rss() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _preflight() -> dict:
    path = ROOT / "reports" / "md022_audio_results.json"
    document = ROOT / "docs" / "milestones" / "MD-022.md"
    body = json.loads(path.read_text(encoding="utf-8"))
    present = sorted(body.get("tests", {}))
    required = ["B_optimized_5min", "C_simultaneous_10min", "D_sustained", "E_barge_10min", "F_recovery"]
    sweep = body.get("tests", {}).get("buffer_sweep", [])
    baseline = body.get("tests", {}).get("A_baseline_5min", {})
    return {
        "source": "reports/md022_audio_results.json",
        "milestone_document_present": document.exists(),
        "documented_verdict": body.get("verdict"),
        "tests_present": present,
        "tests_missing": [name for name in required if name not in body.get("tests", {})],
        "selected_buffer_ms": body.get("selected_buffer_ms"),
        "baseline_5min_underruns": baseline.get("output_underruns"),
        "baseline_5min_input_drops": baseline.get("input_drops"),
        "buffer_sweep_underruns": [row.get("output_underruns") for row in sweep],
        "buffer_sweep_all_zero_underruns": bool(sweep) and all(row.get("output_underruns") == 0 and row.get("input_drops") == 0 for row in sweep),
        "stall": body.get("tests", {}).get("stall"),
        "calibration_reliable": (body.get("calibration") or {}).get("reliable"),
        "gate": "PARTIAL",
        "decision": "Proceed with neural measurements on a separate baseline. MD-022 did not record PLAYBACK_RELIABILITY_VALIDATED. The saved run has a 5-minute main-thread playback with 1 underrun and a 45-second filler-thread sweep with zero underruns. The 10-minute run, 30-minute run, barge-in series, and recovery cycles are not in the file.",
    }


def _repeat(call, repeats: int, warmup: int) -> dict:
    cold = float(call())
    for _ in range(warmup):
        call()
    samples = []
    cpus = []
    rss_before = current_rss_bytes()
    for index in range(repeats):
        samples.append(float(call()))
        if index % 4 == 0:
            cpu = current_cpu_percent()
            if cpu is not None:
                cpus.append(cpu)
    rss_after = current_rss_bytes()
    misses = sum(1 for item in samples if item > FRAME_DEADLINE_MS)
    return {
        "cold_start_ms": cold,
        "warmup_discarded": warmup,
        "measured": summarize(samples),
        "deadline_ms": FRAME_DEADLINE_MS,
        "deadline_misses": misses,
        "deadline_miss_rate": misses / len(samples) if samples else None,
        "cpu_percent": summarize(cpus),
        "rss_bytes": {"before": rss_before, "after": rss_after, "growth": None if rss_before is None or rss_after is None else rss_after - rss_before},
    }


def _sequence_bench(model) -> dict:
    rows = {}
    for frames in SUPPORTED_CONTEXTS:
        def call(frames=frames):
            return whole_sequence(model, frames)["milliseconds"]

        rows[str(frames)] = _repeat(call, 12 if frames == 1200 else 20, 1)
        rows[str(frames)]["frames"] = frames
        rows[str(frames)]["tokens"] = frames * 8
        rows[str(frames)]["kind"] = "whole_sequence_recompute"
        rows[str(frames)]["complete_frame_latency"] = False
        gc.collect()
    return rows


def _cache_bench(model) -> dict:
    rows = {}
    for frames in SUPPORTED_CONTEXTS:
        stepper = BlockCacheStep(model, frames, 0)
        zeros = torch.zeros(8, dtype=torch.long)
        fill = []
        for _ in range(frames):
            fill.append(stepper.step(zeros)["seconds"] * 1000.0)
        steady_call = lambda: stepper.step(zeros)["seconds"] * 1000.0
        steady = _repeat(steady_call, 40, 0)
        # The first steady sample is not a cold start of the process. Cold is the first fill frame.
        steady["cold_start_ms"] = fill[0]
        steady["warmup_ms"] = fill[1] if len(fill) > 1 else None
        fill_misses = sum(1 for item in fill if item > FRAME_DEADLINE_MS)
        rows[str(frames)] = {
            "context": frames,
            "fill_frames": frames,
            "fill": summarize(fill),
            "fill_deadline_misses": fill_misses,
            "steady_after_context_full": steady,
            "cache_frames_after_fill": stepper.state.cache_frames(),
            "incremental": True,
            "recomputes_full_window": False,
            "tokens_per_frame": 8,
        }
        gc.collect()
    model.set_max_context(1200)
    return rows


def _recompute_profile(model, limit: int) -> dict:
    rows = {}
    for frames in SUPPORTED_CONTEXTS:
        count = min(frames, limit)
        samples = []
        for length in range(1, count + 1):
            samples.append(whole_sequence(model, length)["milliseconds"])
        rows[str(frames)] = {
            "requested_frames": frames,
            "steps_timed": count,
            "truncated": count < frames,
            "incremental": False,
            "recomputes_full_window": True,
            "per_step": summarize(samples),
            "last_step_ms": samples[-1] if samples else None,
            "note": "Each step calls sequence_forward on the entire prefix. This is not incremental inference.",
        }
        gc.collect()
    return rows


def _tone(samples: int, amplitude: float = 0.05) -> np.ndarray:
    times = np.arange(samples, dtype=np.float32) / MODEL_RATE
    return (amplitude * np.sin(2.0 * np.pi * 440.0 * times)).astype(np.float32)


def _codec_only(stream: NeuralStream) -> dict:
    stream.load_codec()
    encoder = stream.encoder
    decoder = stream.decoder
    encoder.session.reset()
    decoder.session.reset()
    audio = _tone(MODEL_RATE)
    started = time.perf_counter()
    frames, encode_s = encoder.push(audio)
    encode_ms = (time.perf_counter() - started) * 1000.0
    pending_exact = int(encoder.pending())
    second_started = time.perf_counter()
    second_frames, second_encode_s = encoder.push(audio)
    second_encode_ms = (time.perf_counter() - second_started) * 1000.0
    decoded = []
    decode_ms = []
    failures = 0
    for frame in frames:
        t0 = time.perf_counter()
        try:
            wave = np.asarray(decoder.decode_frame(frame), dtype=np.float32).reshape(-1)
        except Exception as exc:
            failures += 1
            decoded.append({"error": str(exc)})
            continue
        decode_ms.append((time.perf_counter() - t0) * 1000.0)
        decoded.append(int(wave.size))
    tail = _tone(100)
    _frames, _seconds = encoder.push(tail)
    return {
        "input_samples": int(audio.size),
        "encoded_frames": len(frames),
        "tokens": len(frames) * 8,
        "encode_call_ms": encode_ms,
        "encoder_reported_seconds": encode_s,
        "second_encode_call_ms": second_encode_ms,
        "second_encoded_frames": len(second_frames),
        "pending_after_exact_second": pending_exact,
        "decode_calls": len(decode_ms),
        "decode": summarize(decode_ms),
        "decoded_sample_counts": decoded[:8],
        "decoded_sample_count_unique": sorted({item for item in decoded if isinstance(item, int)}),
        "decoder_failures": failures,
        "tail_samples_pushed": 100,
        "pending_after_short_tail": int(encoder.pending()),
        "tail_policy": "The frozen adapter keeps a remainder shorter than one hop. This measurement does not zero-fill it.",
        "candidate_c_used": False,
    }


def _run_synthetic(candidate, seconds: float, paced: bool) -> dict:
    stream = NeuralStream(candidate, max_context=150)
    stream.load_codec()
    stream.playback_enabled = True
    stream.energy_barge_in = False
    stream.start()
    try:
        audio = _tone(int(seconds * MODEL_RATE))
        if paced:
            hop = 320
            for offset in range(0, audio.size, hop):
                stamp = time.perf_counter()
                stream.push_samples(audio[offset : offset + hop], stamp)
                time.sleep(hop / MODEL_RATE)
        else:
            stream.push_samples(audio, time.perf_counter())
        idle = stream.wait_until_idle(30.0)
        snap = stream.snapshot()
    finally:
        stream.stop()
    snap["idle"] = idle
    snap["paced"] = paced
    snap["natural_speech"] = False
    snap["context"] = 150
    return snap


def _audio_baseline(seconds: float) -> dict:
    device = MacAudioDevice(output_buffer_ms=13.333)
    session = IoSession(device, threshold=2.0)
    opened = session.start_microphone()
    if opened["state"] != "listening":
        return {"status": "NOT_MEASURED", "error": opened["error"]}
    device.start_continuous_tone(amplitude=0.05)
    time.sleep(0.3)
    device.reset_counters()
    started = time.perf_counter()
    rss_before = current_rss_bytes()
    cpus = []
    next_tick = started + 1.0
    try:
        while time.perf_counter() - started < seconds:
            session.pump(0.02)
            now = time.perf_counter()
            if now >= next_tick:
                cpu = current_cpu_percent()
                if cpu is not None:
                    cpus.append(cpu)
                next_tick += 1.0
        return {
            "status": "MEASURED",
            "buffer_ms": device.output_buffer_ms,
            "elapsed_seconds": time.perf_counter() - started,
            "input_chunks": device.input_callbacks,
            "input_drops": device.dropped_input_chunks,
            "output_callbacks": device.output_callbacks,
            "output_underruns": device.output_underruns,
            "input_callback": summarize(device.input_callback_ms),
            "output_callback": summarize(device.output_callback_ms),
            "cpu_percent": summarize(cpus),
            "rss_before": rss_before,
            "rss_after": current_rss_bytes(),
            "label": "Separate MD-023 baseline on the filler-thread tone. This does not finish the missing MD-022 10-minute or 30-minute runs.",
        }
    finally:
        device.stop_continuous_tone()
        session.stop_microphone()


def _live(candidate, device: MacAudioDevice, seconds: float, playback: bool, energy: bool) -> dict:
    stream = NeuralStream(candidate, device=device, max_context=150)
    stream.load_codec()
    stream.playback_enabled = playback
    stream.energy_barge_in = energy
    device.reset_counters()
    counters_start = read_device_counters(device, "after_reset_before_window")
    rss_before = current_rss_bytes()
    stream.start()
    started = time.perf_counter()
    cpus = []
    next_tick = started + 1.0
    try:
        while time.perf_counter() - started < seconds:
            time.sleep(0.05)
            now = time.perf_counter()
            if now >= next_tick:
                cpu = current_cpu_percent()
                if cpu is not None:
                    cpus.append(cpu)
                next_tick += 1.0
        idle = stream.wait_until_idle(2.0)
        snap = stream.snapshot()
    finally:
        stream.stop()
    snap["idle_after_window"] = idle
    snap["elapsed_seconds"] = time.perf_counter() - started
    snap["cpu_window"] = summarize(cpus)
    snap["rss_before"] = rss_before
    snap["rss_after"] = current_rss_bytes()
    counters_after_stop = read_device_counters(device, "after_stream_stop")
    window = snap.get("audio_counters")
    snap["counter_delta_snapshot"] = None if window is None else counter_delta(counters_start, window)
    snap["counter_delta_including_shutdown"] = counter_delta(counters_start, counters_after_stop)
    snap["input_drops"] = device.dropped_input_chunks
    snap["input_callbacks"] = device.input_callbacks
    snap["output_callbacks"] = device.output_callbacks
    snap["output_underruns"] = snap.get("underruns")
    snap["output_underruns_after_shutdown"] = device.output_underruns
    snap["underrun_sampling_note"] = "output_underruns copies the pipeline snapshot. output_underruns_after_shutdown is a later read while callbacks can still run during stop()."
    snap["input_callback"] = summarize(list(device.input_callback_ms))
    snap["output_callback"] = summarize(list(device.output_callback_ms))
    snap["playback_requested"] = playback
    snap["energy_barge_in"] = energy
    return snap


def _barge(candidate, device: MacAudioDevice) -> dict:
    stream = NeuralStream(candidate, device=device, max_context=150)
    stream.load_codec()
    stream.playback_enabled = True
    stream.energy_barge_in = False
    device.reset_counters()
    stream.start()
    try:
        time.sleep(1.0)
        before = stream.snapshot()
        cancel = stream.request_cancel()
        time.sleep(0.3)
        during = stream.snapshot()
        time.sleep(1.5)
        after = stream.snapshot()
    finally:
        stream.stop()
    return {
        "capture_before": before["capture_reads"],
        "capture_during": during["capture_reads"],
        "capture_after": after["capture_reads"],
        "capture_continued": after["capture_reads"] > before["capture_reads"],
        "cancel": cancel,
        "cancelled": after["cancelled"],
        "stale_rejected": after["stale_rejected"],
        "infer_cancel": after["latency"]["infer_cancel"],
        "output_cancel": after["latency"]["output_cancel"],
        "stale_reject": after["latency"]["stale_reject"],
        "encoded_after": after["encoded_frames"],
        "encoded_before": before["encoded_frames"],
        "new_cycle_encoded": after["encoded_frames"] >= before["encoded_frames"],
        "workers_stopped": stream.workers_alive() == [],
        "input_drops": device.dropped_input_chunks,
        "output_underruns": device.output_underruns,
        "natural_speech": False,
    }


def _sustain(candidate, device: MacAudioDevice, seconds: float) -> dict:
    stream = NeuralStream(candidate, device=device, max_context=150)
    stream.load_codec()
    stream.playback_enabled = True
    stream.energy_barge_in = False
    device.reset_counters()
    counters_start = read_device_counters(device, "after_reset_before_window")
    rss_before = current_rss_bytes()
    stream.start()
    started = time.perf_counter()
    cpus = []
    rss = []
    next_tick = started + 1.0
    aborted = None
    try:
        while time.perf_counter() - started < seconds:
            time.sleep(0.2)
            now = time.perf_counter()
            if now < next_tick:
                continue
            cpu = current_cpu_percent()
            if cpu is not None:
                cpus.append(cpu)
            current = current_rss_bytes()
            if current is not None:
                rss.append(current)
                if rss_before is not None and current - rss_before > 400_000_000:
                    aborted = "rss grew by more than 400 MB"
                    break
            if stream.inference_errors > 20 or stream.decoder_failures > 20:
                aborted = "error count exceeded 20"
                break
            if not any(thread.is_alive() for thread in stream.threads):
                aborted = "workers exited"
                break
            next_tick += 1.0
        snap = stream.snapshot()
    finally:
        stream.stop()
    growth = None if not rss or rss_before is None else max(rss) - rss_before
    snap.update(
        {
            "requested_seconds": seconds,
            "elapsed_seconds": time.perf_counter() - started,
            "aborted": aborted,
            "cpu_percent": summarize(cpus),
            "rss_before": rss_before,
            "rss_max": max(rss) if rss else None,
            "rss_growth": growth,
            "counter_delta_snapshot": None if snap.get("audio_counters") is None else counter_delta(counters_start, snap["audio_counters"]),
            "counter_delta_including_shutdown": counter_delta(counters_start, read_device_counters(device, "after_stream_stop")),
            "input_drops": device.dropped_input_chunks,
            "input_callbacks": device.input_callbacks,
            "output_callbacks": device.output_callbacks,
            "output_underruns": snap.get("underruns"),
            "output_underruns_after_shutdown": device.output_underruns,
            "underrun_sampling_note": "output_underruns copies the pipeline snapshot. output_underruns_after_shutdown is a later read while callbacks can still run during stop().",
            "input_callback": summarize(list(device.input_callback_ms)),
            "output_callback": summarize(list(device.output_callback_ms)),
            "energy_barge_in": False,
            "reason_energy_disabled": "The sustained window measures transport. Acoustic self-triggering is a separate short test.",
        }
    )
    return snap


def _slim(snap: dict) -> dict:
    """Drop bulky nested objects the report already stores elsewhere."""
    kept = dict(snap)
    kept.pop("architecture", None)
    kept.pop("equivalence", None)
    return kept


def _tests() -> dict:
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    return {
        "ran": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "failure_names": [item[0].id() for item in result.failures],
        "error_names": [item[0].id() for item in result.errors],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--recompute-limit", type=int, default=1200)
    parser.add_argument("--baseline-seconds", type=float, default=30.0)
    parser.add_argument("--sustain", type=float, default=600.0)
    parser.add_argument("--extend", type=float, default=1800.0)
    parser.add_argument("--skip-live", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    payload: dict = {
        "stamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": "MacBookAir10,1",
        "cpu": "Apple M1",
        "torch_threads": torch.get_num_threads(),
        "device": "cpu",
        "precision": "float32",
        "mps_used": False,
        "nnpack": "Torch reported that NNPACK could not initialize because the hardware is unsupported. Measured times include that backend.",
        "preflight": _preflight(),
        "saved_audio_files": [],
        "natural_speech": False,
        "language_competence": False,
        "full_duplex_conversation": False,
    }
    _save(args.out, payload)
    payload["integrity_before"] = frozen_report()
    candidate = UntrainedCandidate()
    payload["model"] = {
        "loaded": True,
        "trained": False,
        "parameters": candidate.parameters,
        "optimizer_steps": candidate.optimizer_steps,
        "configuration_sha256": configuration_hash(),
        "weight_fingerprint": weight_fingerprint(candidate.model),
        "package": package_report(candidate.model),
    }
    payload["architecture"] = architecture_facts(candidate.model)
    _save(args.out, payload)
    print("sequence", flush=True)
    payload["sequence_forward"] = _sequence_bench(candidate.model)
    _save(args.out, payload)
    print("equivalence", flush=True)
    payload["equivalence"] = cache_matches_sequence(candidate.model, frames=6, max_context=64)
    candidate.model.set_max_context(1200)
    _save(args.out, payload)
    print("cache", flush=True)
    payload["block_cache"] = _cache_bench(candidate.model)
    _save(args.out, payload)
    print("recompute", flush=True)
    payload["recompute_prefix"] = _recompute_profile(candidate.model, args.recompute_limit)
    _save(args.out, payload)
    stream = NeuralStream(candidate, max_context=1200)
    print("codec", flush=True)
    payload["codec_only"] = _codec_only(stream)
    _save(args.out, payload)
    print("synthetic", flush=True)
    payload["synthetic_burst"] = _slim(_run_synthetic(candidate, 1.0, paced=False))
    payload["synthetic_paced"] = _slim(_run_synthetic(candidate, 3.0, paced=True))
    _save(args.out, payload)
    if not args.skip_live:
        print("baseline", flush=True)
        try:
            payload["audio_baseline"] = _audio_baseline(args.baseline_seconds)
        except AudioHardwareError as exc:
            payload["audio_baseline"] = {"status": "NOT_MEASURED", "error": str(exc)}
        _save(args.out, payload)
        print("live", flush=True)
        try:
            device = MacAudioDevice(output_buffer_ms=13.333)
            session = IoSession(device, threshold=2.0)
            opened = session.start_microphone()
            payload["live_open"] = {"state": opened["state"], "error": opened["error"], "rate": device.device_rate, "conversion": device.rate_conversion}
            if opened["state"] == "listening":
                payload["live_to_inference"] = _slim(_live(candidate, device, 5.0, playback=False, energy=False))
                _save(args.out, payload)
                payload["full_pipeline"] = _slim(_live(candidate, device, 8.0, playback=True, energy=True))
                _save(args.out, payload)
                payload["barge_in"] = _barge(candidate, device)
                _save(args.out, payload)
                if args.sustain > 0 and payload["full_pipeline"].get("inference_errors", 1) == 0:
                    print("sustain", args.sustain, flush=True)
                    payload["sustain_10min_request"] = _slim(_sustain(candidate, device, args.sustain))
                    _save(args.out, payload)
                    sustain = payload["sustain_10min_request"]
                    healthy = sustain.get("aborted") is None and sustain.get("inference_errors", 1) == 0 and (sustain.get("rss_growth") or 0) < 200_000_000
                    if args.extend > 0 and healthy:
                        print("extend", args.extend, flush=True)
                        payload["sustain_30min_request"] = _slim(_sustain(candidate, device, args.extend))
                    elif args.extend > 0:
                        payload["sustain_30min_request"] = {"status": "NOT_RUN", "reason": "the preceding sustained window was not healthy enough"}
            session.stop_microphone()
        except AudioHardwareError as exc:
            payload["live_open"] = {"state": "error", "error": str(exc)}
        _save(args.out, payload)
    payload["integrity_after"] = frozen_report()
    payload["weight_fingerprint_after"] = weight_fingerprint(candidate.model)
    payload["weights_unchanged"] = payload["weight_fingerprint_after"] == payload["model"]["weight_fingerprint"]
    payload["optimizer_steps_after"] = candidate.optimizer_steps
    payload["governance"] = {
        "project": project_status()["status"],
        "training_allowed": project_status()["training_allowed"],
        "training_authorized": evaluate(ROOT)["training_authorized"],
        "real_training_executed": False,
        "optimizer_steps": candidate.optimizer_steps,
    }
    payload["peak_rss_bytes"] = _peak_rss()
    if not args.skip_tests:
        print("tests", flush=True)
        payload["tests"] = _tests()
    _save(args.out, payload)
    print("done", args.out, flush=True)


if __name__ == "__main__":
    main()
