"""Fixed-capacity float ring. The audio callback copies out of this. It does not allocate."""

from __future__ import annotations

import threading

import numpy as np


class SampleRing:
    def __init__(self, capacity: int):
        if int(capacity) < 1:
            raise ValueError("ring capacity must be positive")
        self.capacity = int(capacity)
        self.storage = np.zeros(self.capacity, dtype=np.float32)
        self._read = 0
        self._size = 0
        self._lock = threading.Lock()

    def size(self) -> int:
        with self._lock:
            return self._size

    def free(self) -> int:
        with self._lock:
            return self.capacity - self._size

    def push_drop_oldest(self, samples: np.ndarray) -> tuple[int, int]:
        """Copy samples in. If capacity would be exceeded, discard the oldest frames first."""
        audio = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        with self._lock:
            discarded = 0
            if audio.size >= self.capacity:
                discarded += int(audio.size - self.capacity)
                audio = audio[-self.capacity :]
            overflow = self._size + int(audio.size) - self.capacity
            if overflow > 0:
                self._read = (self._read + overflow) % self.capacity
                self._size -= overflow
                discarded += int(overflow)
            self._copy_in(audio)
            return int(audio.size), discarded

    def pull(self, dest: np.ndarray) -> int:
        """Copy queued frames into dest and zero the unfilled tail."""
        need = int(dest.size)
        with self._lock:
            take = min(need, self._size)
            if take:
                first = min(take, self.capacity - self._read)
                dest[:first] = self.storage[self._read : self._read + first]
                rest = take - first
                if rest:
                    dest[first:take] = self.storage[:rest]
                self._read = (self._read + take) % self.capacity
                self._size -= take
            if take < need:
                dest[take:need] = 0
            return take

    def clear(self) -> int:
        with self._lock:
            cleared = self._size
            self._size = 0
            return cleared

    def _copy_in(self, audio: np.ndarray) -> None:
        take = int(audio.size)
        if take == 0:
            return
        start = (self._read + self._size) % self.capacity
        first = min(take, self.capacity - start)
        self.storage[start : start + first] = audio[:first]
        rest = take - first
        if rest:
            self.storage[:rest] = audio[first:take]
        self._size += take
