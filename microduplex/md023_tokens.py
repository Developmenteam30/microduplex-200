"""Token and frame checks for the MD-023 streaming path.

These checks reject malformed codec ids before they reach the decoder.
They do not repair tokens and they do not invent speech.
"""

from __future__ import annotations

import numpy as np
import torch

HOP = 320
CODEBOOKS = 8
VOCAB = 1024
FRAME_HZ = 75
FRAME_DEADLINE_MS = 1000.0 / FRAME_HZ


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


def _issues_for_frame(tensor: torch.Tensor) -> list[str]:
    issues = []
    if tensor.ndim != 1 or int(tensor.shape[0]) != CODEBOOKS:
        issues.append(f"shape:{tuple(tensor.shape)}")
        return issues
    if tensor.dtype != torch.long:
        issues.append("dtype")
        return issues
    if int(tensor.min()) < 0 or int(tensor.max()) >= VOCAB:
        issues.append("range")
    return issues


def validate_input_frame(codes: torch.Tensor) -> dict:
    tensor = torch.as_tensor(codes)
    flat = tensor.reshape(-1)
    issues = _issues_for_frame(flat)
    if tensor.ndim != 1 and flat.numel() != CODEBOOKS:
        issues.append("codebooks")
    return {
        "ok": not issues,
        "issues": issues,
        "codebooks": CODEBOOKS,
        "vocab": VOCAB,
        "layout": "[8]",
    }


def validate_output_tokens(codes: torch.Tensor) -> dict:
    """Same contract as input frames. Invalid output is not audio."""
    return validate_input_frame(codes)


def validate_sequence(codes: torch.Tensor) -> dict:
    tensor = torch.as_tensor(codes)
    issues = []
    if tensor.ndim != 3 or int(tensor.shape[0]) < 1 or int(tensor.shape[-1]) != CODEBOOKS:
        issues.append(f"shape:{tuple(tensor.shape)}")
    elif tensor.dtype != torch.long:
        issues.append("dtype")
    elif tensor.numel() and (int(tensor.min()) < 0 or int(tensor.max()) >= VOCAB):
        issues.append("range")
    frames = int(tensor.shape[1]) if tensor.ndim == 3 else 0
    return {
        "ok": not issues,
        "issues": issues,
        "frames": frames,
        "codebooks": CODEBOOKS if not issues or (tensor.ndim == 3 and tensor.shape[-1] == CODEBOOKS) else None,
        "layout": "[batch, time, 8]",
    }


def frame_order_ok(indices: list[int]) -> dict:
    missing = []
    if indices:
        previous = indices[0]
        for index in indices[1:]:
            if index != previous + 1:
                missing.append(index)
            previous = index
    return {"ok": not missing, "missing_or_reordered": missing, "count": len(indices)}


class HopFramer:
    """Keep a short remainder. A partial hop is not discarded."""

    def __init__(self, hop: int = HOP):
        self.hop = hop
        self.pending = np.zeros(0, dtype=np.float32)
        self.frames_emitted = 0
        self.samples_accepted = 0

    def push(self, samples: np.ndarray) -> list[np.ndarray]:
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        self.samples_accepted += int(audio.size)
        if audio.size:
            self.pending = np.concatenate((self.pending, audio))
        frames = []
        while self.pending.size >= self.hop:
            frames.append(np.ascontiguousarray(self.pending[: self.hop]))
            self.pending = self.pending[self.hop :].copy()
            self.frames_emitted += 1
        return frames

    def pending_samples(self) -> int:
        return int(self.pending.size)

    def reset(self) -> None:
        self.pending = np.zeros(0, dtype=np.float32)
        self.frames_emitted = 0
        self.samples_accepted = 0


class DropQueue:
    """Bounded queue. A full put drops the new item and counts backpressure."""

    def __init__(self, maxsize: int):
        if maxsize < 1:
            raise ValueError("maxsize")
        self.maxsize = maxsize
        self.dropped = 0
        self.accepted = 0
        self._items: list = []
        self._cv = __import__("threading").Condition()

    def put(self, item) -> bool:
        with self._cv:
            if len(self._items) >= self.maxsize:
                self.dropped += 1
                return False
            self._items.append(item)
            self.accepted += 1
            self._cv.notify()
            return True

    def get(self, timeout: float):
        with self._cv:
            if not self._items:
                self._cv.wait(timeout)
            if not self._items:
                return None
            return self._items.pop(0)

    def drain(self) -> int:
        with self._cv:
            count = len(self._items)
            self._items.clear()
            return count

    def depth(self) -> int:
        with self._cv:
            return len(self._items)
