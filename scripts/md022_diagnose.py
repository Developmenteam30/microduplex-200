"""MD-022 cause check on the unchanged MD-021 playback loop. No files of audio are kept."""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from microduplex.mac_audio import MacAudioDevice
from microduplex.md021_io import IoSession, summarize

durations_us = []
gaps_ms = []
underrun_gaps_ms = []
last_callback = {"t": None}
gc_pauses_ms = []


def _on_gc(phase, info):
    if phase == "start":
        info["t"] = time.perf_counter()
    elif phase == "stop" and "t" in info:
        gc_pauses_ms.append((time.perf_counter() - info["t"]) * 1000.0)


def wrap(device: MacAudioDevice) -> None:
    original = device._on_output

    def timed(queue_ref, buffer):
        now = time.perf_counter()
        if last_callback["t"] is not None:
            gap = (now - last_callback["t"]) * 1000.0
            if len(gaps_ms) < 20000:
                gaps_ms.append(gap)
        before = device.output_underruns
        started = time.perf_counter()
        original(queue_ref, buffer)
        if len(durations_us) < 20000:
            durations_us.append((time.perf_counter() - started) * 1_000_000.0)
        if device.output_underruns > before and last_callback["t"] is not None:
            underrun_gaps_ms.append((now - last_callback["t"]) * 1000.0)
        last_callback["t"] = time.perf_counter()

    device._on_output = timed


def old_loop(session: IoSession, seconds: float) -> dict:
    started = time.perf_counter()
    drops = session.device.dropped_input_chunks
    underruns = session.device.output_underruns
    chunks = session.chunks_seen
    loops = 0
    loop_gaps = []
    previous = started
    session.start_playback()
    while time.perf_counter() - started < seconds:
        now = time.perf_counter()
        loop_gaps.append((now - previous) * 1000.0)
        previous = now
        if session.playing and session.device.output_depth() < 4:
            session.fill_tone(2)
        session.pump(0.02)
        loops += 1
    return {
        "seconds": time.perf_counter() - started,
        "loops": loops,
        "chunks": session.chunks_seen - chunks,
        "drops": session.device.dropped_input_chunks - drops,
        "underruns": session.device.output_underruns - underruns,
        "loop_gap": summarize(loop_gaps),
        "loop_gap_max_ms": max(loop_gaps) if loop_gaps else None,
    }


def stall_test(session: IoSession) -> list[dict]:
    rows = []
    for stall_ms in (20, 40, 80, 120):
        session.start_playback()
        end = time.perf_counter() + 0.3
        while time.perf_counter() < end:
            if session.device.output_depth() < 6:
                session.fill_tone(4)
            session.pump(0.005)
        before = session.device.output_underruns
        time.sleep(stall_ms / 1000.0)
        time.sleep(0.15)
        rows.append(
            {
                "producer_stall_ms": stall_ms,
                "underruns_after_stall": session.device.output_underruns - before,
                "queue_depth_after": session.device.output_depth(),
            }
        )
        session.stop_playback()
        session.device.drop_output()
    return rows


def main() -> None:
    gc.callbacks.append(_on_gc)
    device = MacAudioDevice()
    session = IoSession(device, threshold=0.2)
    opened = session.start_microphone()
    print("open", opened["state"], opened["error"], flush=True)
    if opened["state"] != "listening":
        return
    wrap(device)
    baseline = old_loop(session, 60.0)
    stalls = stall_test(session)
    session.stop_microphone()
    alloc_us = []
    for _ in range(200):
        started = time.perf_counter()
        piece = np.zeros(0, dtype=np.float32)
        joined = np.concatenate([piece, np.zeros(320, dtype=np.float32)])
        play = np.zeros(320, dtype=np.float32)
        play[:320] = joined[:320]
        alloc_us.append((time.perf_counter() - started) * 1_000_000.0)
    del piece, joined, play
    print("baseline", baseline, flush=True)
    print("stalls", stalls, flush=True)
    print("callback_us", summarize([item / 1000.0 for item in durations_us]), "n", len(durations_us), flush=True)
    print("callback_gap_ms", summarize(gaps_ms), flush=True)
    print("underrun_callback_gaps", summarize(underrun_gaps_ms), "n", len(underrun_gaps_ms), flush=True)
    print("gc_pauses", summarize(gc_pauses_ms), "n", len(gc_pauses_ms), flush=True)
    print("alloc_like_callback_us", summarize([item / 1000.0 for item in alloc_us]), flush=True)
    print("rate", device.device_rate, device.rate_conversion, "buffer_bytes", device._buffer_bytes, flush=True)


if __name__ == "__main__":
    main()
