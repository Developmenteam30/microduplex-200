"""Local microphone and speaker session.

Capture starts only when start_microphone is called. Samples are measured and
dropped. Nothing is written to disk and nothing is sent off the machine.
Signal-level interruption is not speech recognition.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np

from microduplex.mac_audio import MODEL_RATE, AudioHardwareError

HOP = 320
STATES = ("not_started", "permission_requested", "listening", "paused", "error")


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
    return {
        "n": len(values),
        "p50_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "p99_ms": percentile(values, 99),
        "max_ms": max(values),
    }


def test_tone(frames: int = HOP, frequency: float = 440.0, amplitude: float = 0.05) -> np.ndarray:
    times = np.arange(frames, dtype=np.float32) / MODEL_RATE
    return (amplitude * np.sin(2.0 * np.pi * frequency * times)).astype(np.float32)


class IoSession:
    def __init__(self, device=None, threshold: float = 0.2):
        self.device = device
        self.threshold = threshold
        self.state = "not_started"
        self.error = None
        self.playing = False
        self.started_at = None
        self.interrupts = 0
        self.cancellation_ms: list[float] = []
        self.input_intervals_ms: list[float] = []
        self.queue_depths: list[int] = []
        self.chunks_seen = 0
        self.capture_open_after_cancel = False
        self._last_input = None
        self.output_buffer_ms = 13.333
        self.hardware_stop_ms: list[float] = []
        self._saved_paths: list[str] = []
        self._recent_events: deque[str] = deque(maxlen=16)

    def start_microphone(self) -> dict:
        """User action. Opens the device and requests the system permission."""
        if self.device is None:
            self.state = "error"
            self.error = "no audio device"
            return self.status()
        self.state = "permission_requested"
        try:
            self.device.start()
        except AudioHardwareError as exc:
            self.state = "error"
            self.error = str(exc)
            return self.status()
        self.state = "listening"
        self.started_at = time.perf_counter()
        self.error = None
        return self.status()

    def stop_microphone(self) -> dict:
        if self.device is not None and getattr(self.device, "started", False):
            self.device.close()
        self.playing = False
        self.state = "not_started"
        return self.status()

    def pause(self) -> dict:
        if self.state == "listening":
            self.playing = False
            if self.device is not None:
                self.device.drop_output()
            self.state = "paused"
        return self.status()

    def resume(self) -> dict:
        if self.state == "paused" and self.device is not None and getattr(self.device, "started", False):
            self.state = "listening"
        return self.status()

    def mark_disconnected(self) -> dict:
        self.error = "device disconnected"
        self.playing = False
        if self.device is not None and getattr(self.device, "started", False):
            self.device.close()
        self.state = "error"
        return self.status()

    def start_playback(self, mode: str = "chunks") -> dict:
        if self.state != "listening" or self.device is None:
            return self.status()
        self.playing = True
        if mode == "continuous" and hasattr(self.device, "start_continuous_tone"):
            self.device.start_continuous_tone()
        else:
            self.device.write(test_tone())
        self._recent_events.append("playback")
        return self.status()

    def stop_playback(self) -> dict:
        self.playing = False
        if self.device is not None:
            self.device.drop_output()
        return self.status()

    def observe(self, samples: np.ndarray, perf: float | None = None) -> dict:
        """Measure one input chunk, then drop it. Does not write a file."""
        if self.state != "listening":
            return {"ignored": True, "state": self.state}
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        now = time.perf_counter() if perf is None else perf
        if self._last_input is not None:
            self.input_intervals_ms.append((now - self._last_input) * 1000.0)
        self._last_input = now
        self.chunks_seen += 1
        if self.device is not None:
            self.queue_depths.append(int(self.device.input_depth()))
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        cancelled = False
        if self.playing and peak >= self.threshold:
            started = time.perf_counter()
            if self.device is not None and hasattr(self.device, "interrupt_output"):
                info = self.device.interrupt_output()
                self.cancellation_ms.append(float(info["application_ms"]))
                self.hardware_stop_ms.append(float(info["hardware_ms"]))
            elif self.device is not None:
                self.device.drop_output()
                self.cancellation_ms.append((time.perf_counter() - started) * 1000.0)
            self.playing = False
            self.interrupts += 1
            cancelled = True
            self.capture_open_after_cancel = self.state == "listening" and getattr(self.device, "started", False)
            self._recent_events.append("barge_in")
        del audio
        return {
            "peak": peak,
            "cancelled": cancelled,
            "state": self.state,
            "capture_continues": self.state == "listening",
        }

    def pump(self, timeout: float = 0.05) -> dict | None:
        if self.device is None or self.state != "listening":
            return None
        chunk = self.device.read(timeout)
        if chunk is None:
            return None
        result = self.observe(chunk.samples, chunk.perf_counter)
        del chunk
        return result

    def fill_tone(self, hops: int = 1) -> None:
        if self.device is None or not self.playing:
            return
        for _ in range(hops):
            self.device.write(test_tone())

    def status(self) -> dict:
        elapsed = 0.0 if self.started_at is None or self.state == "not_started" else time.perf_counter() - self.started_at
        device = self.device
        return {
            "state": self.state,
            "error": self.error,
            "playing": self.playing,
            "permission": self.state,
            "session_seconds": elapsed,
            "interrupts": self.interrupts,
            "chunks_seen": self.chunks_seen,
            "input_drops": 0 if device is None else int(getattr(device, "dropped_input_chunks", 0)),
            "input_overruns": 0 if device is None else int(getattr(device, "input_overruns", 0)),
            "output_underruns": 0 if device is None else int(getattr(device, "output_underruns", 0)),
            "input_depth": 0 if device is None else int(device.input_depth()),
            "output_depth": 0 if device is None else int(device.output_depth()),
            "sample_rate": None if device is None else getattr(device, "device_rate", None),
            "output_buffer_ms": None if device is None else getattr(device, "output_buffer_ms", self.output_buffer_ms),
            "max_output_gap_ms": None if device is None else getattr(device, "max_output_gap_ms", None),
            "late_output_callbacks": 0 if device is None else int(getattr(device, "late_output_callbacks", 0)),
            "cancellation": summarize(self.cancellation_ms),
            "hardware_stop": summarize(self.hardware_stop_ms),
            "acoustic_interruption_ms": None,
            "input_interval": summarize(self.input_intervals_ms),
            "saved_audio_files": list(self._saved_paths),
            "detector": "signal_peak",
            "speech_activity_detection": False,
            "semantic_interruption": False,
            "neural_full_duplex": False,
        }
