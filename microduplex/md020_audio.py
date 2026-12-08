"""Frame buffers for a streaming session. Energy activity is not a neural model."""

from __future__ import annotations

from collections import deque

import numpy as np

HOP = 320
RATE = 24_000
FRAME_MS = 1000.0 / 75.0


def frame_activity(samples: np.ndarray, threshold: float = 0.02) -> bool:
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return False
    return float(np.max(np.abs(audio))) >= threshold


class FrameQueue:
    """Bounded queue. A full push drops the oldest frame. An empty pull is an underrun."""

    def __init__(self, name: str, limit: int = 8):
        self.name = name
        self.limit = limit
        self.frames: deque[dict] = deque()
        self.dropped = 0
        self.underruns = 0

    def push(self, samples: np.ndarray, time_ms: float) -> dict:
        frame = {
            "samples": np.asarray(samples, dtype=np.float32).reshape(-1).copy(),
            "time_ms": time_ms,
            "active": frame_activity(samples),
        }
        if len(self.frames) >= self.limit:
            self.frames.popleft()
            self.dropped += 1
        self.frames.append(frame)
        return frame

    def pull(self, time_ms: float) -> dict:
        if not self.frames:
            self.underruns += 1
            return {"samples": np.zeros(HOP, dtype=np.float32), "time_ms": time_ms, "active": False, "underrun": True}
        frame = self.frames.popleft()
        frame["underrun"] = False
        return frame

    def clear(self) -> int:
        dropped = len(self.frames)
        self.frames.clear()
        self.dropped += dropped
        return dropped
