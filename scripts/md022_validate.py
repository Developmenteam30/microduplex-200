"""MD-022 measurements. Microphone samples are scored and discarded. Nothing is uploaded."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from microduplex.candidate_c_config import configuration_hash  # noqa: E402
from microduplex.mac_audio import MODEL_RATE, MacAudioDevice  # noqa: E402
from microduplex.md020_candidate import UntrainedCandidate  # noqa: E402
from microduplex.md021_io import IoSession, summarize  # noqa: E402
from microduplex.project_gate import project_status  # noqa: E402
from microduplex.training_gate import evaluate  # noqa: E402

CHECKPOINT = Path.home() / ".cache/torch/hub/checkpoints/encodec_24khz-d7cc33bc.th"
REPORT = ROOT / "reports" / "md022_audio_results.json"
REF = np.sin(2.0 * np.pi * 440.0 * np.arange(4096, dtype=np.float32) / MODEL_RATE).astype(np.float32)
GC_PAUSES: list[float] = []


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cpu() -> float | None:
    try:
        text = subprocess.check_output(["ps", "-o", "%cpu=", "-p", str(os.getpid())], text=True).strip()
        return float(text)
    except (subprocess.CalledProcessError, ValueError):
        return None


def _rss() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _on_gc(phase, info):
    if phase == "start":
        info["t0"] = time.perf_counter()
    elif "t0" in info:
        GC_PAUSES.append((time.perf_counter() - info["t0"]) * 1000.0)


def _energy(samples: np.ndarray) -> float:
    count = int(samples.size)
    if count == 0 or count > REF.size:
        return 0.0
    return abs(float(np.dot(samples, REF[:count]) / count))


def _open(buffer_ms: float) -> tuple[MacAudioDevice, IoSession]:
    device = MacAudioDevice(output_buffer_ms=buffer_ms)
    session = IoSession(device, threshold=2.0)
    opened = session.start_microphone()
    if opened["state"] != "listening":
        device.close()
        raise RuntimeError(opened["error"] or "microphone did not start")
    return device, session


def _window(device: MacAudioDevice, session: IoSession, seconds: float, mode: str) -> dict:
    session.playing = True
    if mode == "filler":
        device.start_continuous_tone(amplitude=0.05)
    else:
        session.start_playback("chunks")
        end = time.perf_counter() + 0.25
        while time.perf_counter() < end:
            if device.output_depth() < 4:
                session.fill_tone(2)
            session.pump(0.01)
    time.sleep(0.2)
    device.reset_counters()
    session.input_intervals_ms.clear()
    session.queue_depths.clear()
    chunks_before = session.chunks_seen
    rss_start = _rss()
    cpus = []
    rss_samples = []
    per_second = []
    last_underruns = 0
    next_tick = time.perf_counter() + 1.0
    started = time.perf_counter()
    max_in = 0
    max_out = 0
    while time.perf_counter() - started < seconds:
        if mode == "main" and device.output_depth() < 4:
            session.fill_tone(2)
        session.pump(0.02)
        max_in = max(max_in, device.input_depth())
        max_out = max(max_out, device.output_depth())
        now = time.perf_counter()
        if now >= next_tick:
            per_second.append(device.output_underruns - last_underruns)
            last_underruns = device.output_underruns
            cpus.append(_cpu())
            rss_samples.append(_rss())
            next_tick += 1.0
    elapsed = time.perf_counter() - started
    callbacks = device.output_callbacks
    underruns = device.output_underruns
    late = device.late_output_callbacks
    gap_summary = summarize(device.output_gap_ms)
    gap_max = device.max_output_gap_ms
    callback_summary = summarize(device.output_callback_ms)
    input_callback_summary = summarize(device.input_callback_ms)
    device.drop_output()
    session.playing = False
    usable_cpu = [item for item in cpus if item is not None]
    result = {
        "mode": mode,
        "buffer_ms": device.output_buffer_ms,
        "elapsed_seconds": elapsed,
        "input_chunks": session.chunks_seen - chunks_before,
        "input_drops": device.dropped_input_chunks,
        "input_overruns": device.input_overruns,
        "output_callbacks": callbacks,
        "output_underruns": underruns,
        "underrun_percent": (100.0 * underruns / callbacks) if callbacks else None,
        "late_output_callbacks": late,
        "output_gap": gap_summary,
        "output_gap_max_ms": gap_max,
        "output_callback": callback_summary,
        "input_callback": input_callback_summary,
        "max_input_depth": max_in,
        "max_output_depth": max_out,
        "seconds_with_underruns": sum(1 for item in per_second if item),
        "max_underruns_in_one_second": max(per_second) if per_second else 0,
        "cpu_percent": {
            "n": len(usable_cpu),
            "p50": summarize(usable_cpu)["p50_ms"],
            "p95": summarize(usable_cpu)["p95_ms"],
            "max": max(usable_cpu) if usable_cpu else None,
        },
        "rss_bytes": {
            "start": rss_start,
            "end": rss_samples[-1] if rss_samples else rss_start,
            "max": max(rss_samples) if rss_samples else rss_start,
        },
    }
    device.reset_counters()
    session.input_intervals_ms.clear()
    session.queue_depths.clear()
    return result


def _stalls(device: MacAudioDevice, session: IoSession) -> dict:
    session.playing = True
    session.start_playback("chunks")
    end = time.perf_counter() + 0.4
    while time.perf_counter() < end:
        if device.output_depth() < 4:
            session.fill_tone(4)
        session.pump(0.002)
    device.reset_counters()
    depth = device.output_depth()
    time.sleep(0.12)
    main_underruns = device.output_underruns
    session.stop_playback()
    device.reset_counters()
    device.start_continuous_tone(amplitude=0.05)
    time.sleep(0.3)
    device.reset_counters()
    time.sleep(0.2)
    filler_underruns = device.output_underruns
    device.stop_continuous_tone()
    session.playing = False
    return {
        "main_thread_pause_ms": 120,
        "main_thread_depth_before": depth,
        "main_thread_underruns": main_underruns,
        "filler_thread_main_pause_ms": 200,
        "filler_thread_underruns": filler_underruns,
    }


def _calibrate(device: MacAudioDevice) -> dict:
    silent = []
    end = time.perf_counter() + 0.4
    while time.perf_counter() < end:
        chunk = device.read(0.05)
        if chunk is not None:
            silent.append(_energy(chunk.samples))
            del chunk
    device.start_continuous_tone(amplitude=0.2, frequency=440.0)
    time.sleep(0.25)
    heard = []
    end = time.perf_counter() + 0.4
    while time.perf_counter() < end:
        chunk = device.read(0.05)
        if chunk is not None:
            heard.append(_energy(chunk.samples))
            del chunk
    device.interrupt_output()
    silent_level = float(np.median(silent)) if silent else 0.0
    heard_level = float(np.median(heard)) if heard else 0.0
    ratio = (heard_level / silent_level) if silent_level > 1e-8 else None
    reliable = bool(ratio is not None and ratio >= 3.0 and heard_level > 1e-4)
    return {
        "silence_samples": len(silent),
        "tone_samples": len(heard),
        "silence_energy": silent_level,
        "tone_energy": heard_level,
        "ratio": ratio,
        "reliable": reliable,
        "method": "microphone correlation with the 440 Hz playback tone",
        "uncertainty": "One input buffer is 13.3 ms. Speaker delay, air path, and room decay are inside the measured tail and are not separated.",
    }


def _one_event(device: MacAudioDevice, event_id: int, position_s: float, calibration: dict) -> dict:
    device.start_continuous_tone(amplitude=0.2, frequency=440.0)
    time.sleep(position_s)
    callbacks_before = device.input_callbacks
    onset = time.perf_counter()
    detected = time.perf_counter()
    info = device.interrupt_output()
    loud_line = float(calibration["tone_energy"])
    last_loud = None
    heard = False
    censored = False
    deadline = time.perf_counter() + (0.5 if calibration["reliable"] else 0.0)
    while time.perf_counter() < deadline:
        chunk = device.read(0.03)
        if chunk is None:
            continue
        level = _energy(chunk.samples)
        stamp = chunk.perf_counter
        del chunk
        if not calibration["reliable"]:
            continue
        if level >= loud_line * 0.5:
            heard = True
            last_loud = stamp
        elif heard and level < loud_line * 0.25:
            break
    else:
        if calibration["reliable"] and heard:
            censored = True
    acoustic = None
    if calibration["reliable"] and last_loud is not None:
        acoustic = (last_loud - onset) * 1000.0
        if censored:
            acoustic = max(acoustic, 500.0)
    return {
        "id": event_id,
        "playback_position_ms": position_s * 1000.0,
        "detection_ms": (detected - onset) * 1000.0,
        "application_ms": info["application_ms"],
        "hardware_ms": info["hardware_ms"],
        "stop_call_ms": info["stop_call_ms"],
        "restart_call_ms": info["restart_call_ms"],
        "hardware_restarted": info["hardware_restarted"],
        "acoustic_ms": acoustic,
        "acoustic_censored": censored,
        "tone_observed_after_cancel": heard,
        "capture_callbacks_after": device.input_callbacks - callbacks_before,
        "capture_continued": device.started and device.input_callbacks > callbacks_before,
        "detector": "scripted interrupt while a tone is playing",
    }


def _event_summary(events: list[dict]) -> dict:
    def column(name: str) -> list[float]:
        return [float(item[name]) for item in events if item.get(name) is not None]

    acoustic = column("acoustic_ms")
    return {
        "events": len(events),
        "capture_continued": sum(1 for item in events if item["capture_continued"]),
        "detection": summarize(column("detection_ms")) | {"min_ms": min(column("detection_ms"), default=None)},
        "application": summarize(column("application_ms")) | {"min_ms": min(column("application_ms"), default=None)},
        "hardware_stop": summarize(column("hardware_ms")) | {"min_ms": min(column("hardware_ms"), default=None)},
        "acoustic": summarize(acoustic) | {"min_ms": min(acoustic, default=None)},
        "acoustic_censored": sum(1 for item in events if item["acoustic_censored"]),
        "acoustic_not_observed": sum(1 for item in events if item["acoustic_ms"] is None),
    }


def _recovery(buffer_ms: float) -> dict:
    cycles = []
    device = MacAudioDevice(output_buffer_ms=buffer_ms)
    session = IoSession(device, threshold=2.0)
    for index in range(5):
        opened = session.start_microphone()
        session.start_playback("continuous")
        time.sleep(0.25)
        session.stop_playback()
        session.stop_microphone()
        cycles.append({"cycle": index, "opened": opened["state"], "closed": session.state})
    session.device = device
    session.mark_disconnected()
    reopened = session.start_microphone()
    session.stop_microphone()
    return {
        "cycles": cycles,
        "disconnect": "application close and reopen, not a cable pull",
        "reopened": reopened["state"],
    }


def _save(payload: dict) -> None:
    REPORT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    gc.callbacks.append(_on_gc)
    payload: dict = {
        "stamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": "MacBookAir10,1",
        "cpu": "Apple M1",
        "os": "macOS 26.5.2",
        "audio_api": "AudioToolbox AudioQueue",
        "tests": {},
        "saved_audio_files": [],
    }
    _save(payload)
    device, session = _open(13.333)
    print("opened", device.device_rate, device.rate_conversion, flush=True)
    payload["device_rate"] = device.device_rate
    payload["rate_conversion"] = device.rate_conversion
    payload["tests"]["stall"] = _stalls(device, session)
    print("stall", payload["tests"]["stall"], flush=True)
    payload["calibration"] = _calibrate(device)
    print("calibration", payload["calibration"], flush=True)
    _save(payload)
    print("test A", flush=True)
    payload["tests"]["A_baseline_5min"] = _window(device, session, 300.0, "main")
    print("A", payload["tests"]["A_baseline_5min"]["output_underruns"], flush=True)
    session.stop_microphone()
    _save(payload)

    sweep = []
    for milliseconds in (5.0, 10.0, 20.0, 40.0, 80.0):
        print("buffer", milliseconds, flush=True)
        trial, trial_session = _open(milliseconds)
        row = _window(trial, trial_session, 45.0, "filler")
        trial_session.stop_microphone()
        sweep.append(row)
        payload["tests"]["buffer_sweep"] = sweep
        _save(payload)
    clean = [row for row in sweep if row["output_underruns"] == 0 and row["input_drops"] == 0]
    pool = clean or sweep
    selected = sorted(pool, key=lambda row: (row["output_underruns"], row["buffer_ms"]))[0]
    payload["selected_buffer_ms"] = selected["buffer_ms"]
    payload["selection_reason"] = "smallest tested buffer with zero underruns and zero input drops" if clean else "lowest underrun count, then smaller buffer"
    print("selected", payload["selected_buffer_ms"], flush=True)

    device, session = _open(payload["selected_buffer_ms"])
    print("test B", flush=True)
    payload["tests"]["B_optimized_5min"] = _window(device, session, 300.0, "filler")
    print("test C", flush=True)
    payload["tests"]["C_simultaneous_10min"] = _window(device, session, 600.0, "filler")
    print("test D", flush=True)
    first = _window(device, session, 1800.0, "filler")
    extended = None
    if first["output_underruns"] == 0 and first["input_drops"] == 0:
        print("test D extension", flush=True)
        extended = _window(device, session, 1800.0, "filler")
    payload["tests"]["D_sustained"] = {"first_30min": first, "extension_30min": extended}
    print("test E", flush=True)
    positions = (0.05, 0.12, 0.25, 0.45)
    events = []
    rss_start = _rss()
    started = time.perf_counter()
    for index in range(100):
        events.append(_one_event(device, index, positions[index % 4], payload["calibration"]))
        resume = time.perf_counter() + 2.0
        device.start_continuous_tone(amplitude=0.05)
        while time.perf_counter() < resume:
            session.pump(0.02)
        device.stop_continuous_tone()
    device.start_continuous_tone(amplitude=0.05)
    while time.perf_counter() - started < 600.0:
        session.pump(0.02)
    device.drop_output()
    payload["tests"]["E_barge_10min"] = {
        "elapsed_seconds": time.perf_counter() - started,
        "summary": _event_summary(events),
        "events": events,
        "rss_end": _rss(),
        "rss_start": rss_start,
    }
    session.stop_microphone()
    print("test F", flush=True)
    payload["tests"]["F_recovery"] = _recovery(payload["selected_buffer_ms"])
    payload["gc_pauses"] = summarize(GC_PAUSES) | {"max_ms": max(GC_PAUSES) if GC_PAUSES else None}
    model = UntrainedCandidate()
    payload["integrity"] = {
        "parameters": model.parameters,
        "optimizer_steps": model.optimizer_steps,
        "trained": model.trained,
        "package_bytes": model.package_bytes,
        "remaining_budget": 200_000_000 - model.package_bytes,
        "project_status": project_status()["status"],
        "training_authorized": evaluate(ROOT)["training_authorized"],
        "hashes": {
            "dialogue_d1.py": _sha(ROOT / "microduplex" / "dialogue_d1.py"),
            "encodec_stream.py": _sha(ROOT / "microduplex" / "encodec_stream.py"),
            "encodec_checkpoint": _sha(CHECKPOINT),
            "configuration_sha256": configuration_hash(),
        },
    }
    payload["peak_rss_bytes"] = _rss()
    _save(payload)
    print("done", payload["selected_buffer_ms"], flush=True)


if __name__ == "__main__":
    main()
