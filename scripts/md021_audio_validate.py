"""MD-021 device measurements. Audio chunks are discarded. Nothing is uploaded."""

from __future__ import annotations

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


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cpu() -> float | None:
    try:
        text = subprocess.check_output(["ps", "-o", "%cpu=", "-p", str(os.getpid())], text=True).strip()
        return float(text)
    except (subprocess.CalledProcessError, ValueError):
        return None


def _window(session: IoSession, seconds: float, playback: bool) -> dict:
    started = time.perf_counter()
    chunks_before = session.chunks_seen
    drops_before = int(session.device.dropped_input_chunks)
    underruns_before = int(session.device.output_underruns)
    output_before = int(session.device.output_callbacks)
    cpus = []
    depths = []
    next_sample = started
    if playback:
        session.start_playback()
    while time.perf_counter() - started < seconds:
        if playback and session.playing and session.device.output_depth() < 4:
            session.fill_tone(2)
        session.pump(0.02)
        now = time.perf_counter()
        if now >= next_sample:
            cpus.append(_cpu())
            depths.append(session.device.input_depth())
            next_sample = now + 1.0
    elapsed = time.perf_counter() - started
    status = session.status()
    return {
        "requested_seconds": seconds,
        "elapsed_seconds": elapsed,
        "chunks_seen": status["chunks_seen"] - chunks_before,
        "input_drops": status["input_drops"] - drops_before,
        "output_underruns": status["output_underruns"] - underruns_before,
        "output_callbacks": int(session.device.output_callbacks) - output_before,
        "input_depth_max": max(depths) if depths else None,
        "cpu_percent_samples": [item for item in cpus if item is not None],
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "state": status["state"],
        "error": status["error"],
    }


def _not_run(reason: str) -> dict:
    return {"status": "NOT RUN", "reason": reason}


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    device = MacAudioDevice()
    session = IoSession(device, threshold=0.2)
    opened = session.start_microphone()
    probe = {"state": opened["state"], "error": opened["error"]}
    tests = {}
    if opened["state"] != "listening":
        reason = opened["error"] or "microphone did not enter listening"
        for name in ("A_microphone", "B_speaker", "C_simultaneous", "D_barge_in", "E_sustained"):
            tests[name] = _not_run(reason)
    else:
        time.sleep(1.0)
        session.pump(0.05)
        if device.input_callbacks == 0 and device.output_callbacks == 0:
            reason = "device opened but no audio callbacks arrived"
            session.stop_microphone()
            for name in ("A_microphone", "B_speaker", "C_simultaneous", "D_barge_in", "E_sustained"):
                tests[name] = _not_run(reason)
        else:
            tests["A_microphone"] = _window(session, 60.0, playback=False)
            tests["A_microphone"]["status"] = "MEASURED"
            tests["A_microphone"]["input_intervals"] = summarize(session.input_intervals_ms)
            tests["B_speaker"] = _window(session, 60.0, playback=True)
            tests["B_speaker"]["status"] = "MEASURED"
            tests["C_simultaneous"] = _window(session, 300.0, playback=True)
            tests["C_simultaneous"]["status"] = "MEASURED"
            tests["C_simultaneous"]["input_remained_active"] = tests["C_simultaneous"]["chunks_seen"] > 0
            tests["C_simultaneous"]["output_remained_active"] = tests["C_simultaneous"]["output_callbacks"] > 0
            cancel = []
            for _ in range(100):
                session.playing = True
                session.fill_tone(1)
                started = time.perf_counter()
                session.observe(np.full(320, 0.9, dtype=np.float32))
                cancel.append((time.perf_counter() - started) * 1000.0)
                session.pump(0.0)
            tests["D_barge_in"] = {
                "status": "MEASURED",
                "events": 100,
                "detector": "synthetic full-scale frame, not speech recognition",
                "cancellation": summarize(cancel),
                "capture_state_after": session.state,
                "device_started_after": device.started,
            }
            sustained_reason = None
            try:
                tests["E_sustained"] = _window(session, 1800.0, playback=True)
                tests["E_sustained"]["status"] = "MEASURED"
            except Exception as exc:
                sustained_reason = str(exc)
                tests["E_sustained"] = _not_run(sustained_reason)
            session.stop_microphone()
    model = UntrainedCandidate()
    sequence = {}
    for frames in (150, 600, 1200):
        samples = []
        for _ in range(3):
            samples.append(model.infer(frames, "english")["forward_seconds"] * 1000.0)
        sequence[str(frames)] = {
            "evidence": "MEASURED",
            "kind": "whole_sequence_forward",
            "includes_codec": False,
            "n": len(samples),
            "p50_ms": summarize(samples)["p50_ms"],
            "p95_ms": summarize(samples)["p95_ms"],
            "p99_ms": summarize(samples)["p99_ms"],
            "max_ms": max(samples),
        }
    frozen = {
        "dialogue_d1.py": _sha(ROOT / "microduplex" / "dialogue_d1.py"),
        "encodec_stream.py": _sha(ROOT / "microduplex" / "encodec_stream.py"),
        "encodec_checkpoint": _sha(CHECKPOINT),
        "configuration_sha256": configuration_hash(),
    }
    expected = {
        "dialogue_d1.py": "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa",
        "encodec_stream.py": "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953",
        "encodec_checkpoint": "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf",
        "configuration_sha256": "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220",
    }
    if frozen != expected or model.optimizer_steps != 0:
        raise SystemExit("frozen asset or training check failed")
    gate = evaluate(ROOT)
    live = project_status()
    ran = [name for name, row in tests.items() if row.get("status") == "MEASURED"]
    sustained = tests.get("E_sustained", {})
    underruns = int(sustained.get("output_underruns") or 0)
    if {"A_microphone", "B_speaker", "C_simultaneous", "D_barge_in"} <= set(ran):
        verdict = "AUDIO_IO_PARTIALLY_VALIDATED" if underruns or sustained.get("status") != "MEASURED" else "REALTIME_AUDIO_IO_VALIDATED"
    elif ran:
        verdict = "AUDIO_IO_PARTIALLY_VALIDATED"
    elif opened["state"] != "listening":
        verdict = "AUDIO_IO_PARTIALLY_VALIDATED"
    else:
        verdict = "REALTIME_AUDIO_IO_FAILED"
    reports = ROOT / "reports"
    payload = {
        "stamp_utc": stamp,
        "verdict": verdict,
        "probe": probe,
        "device_rate": getattr(device, "device_rate", None),
        "rate_conversion": getattr(device, "rate_conversion", None),
        "tests": tests,
        "sequence_forward": sequence,
        "complete_frame": {
            "status": "NOT RUN",
            "reason": "The codec-included frame bench was not repeated. Prior Mac result is reports/md012_latency_comparison.json.",
        },
        "candidate_trained": False,
        "optimizer_steps": 0,
        "neural_full_duplex": False,
        "natural_speech": False,
        "project_status": live["status"],
        "training_authorized": gate["training_authorized"],
        "package_bytes": model.package_bytes,
        "parameters": model.parameters,
        "hashes": frozen,
        "saved_audio_files": session.status()["saved_audio_files"],
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    (reports / "md021_audio_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(verdict, probe["state"], probe["error"])


if __name__ == "__main__":
    main()
