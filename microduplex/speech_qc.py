"""PCM checks for the MD-003A speech pilot.

Thresholds are engineering gates. They are not a listening test.
"""

from __future__ import annotations

import hashlib
import sys
import wave
from array import array
from dataclasses import dataclass
from pathlib import Path


MIN_DURATION_SECONDS = 1.0
MAX_DURATION_SECONDS = 1800.0
CLIP_FRACTION_LIMIT = 0.001
SILENCE_RMS_LIMIT = 0.01
NOISE_FLOOR_LIMIT = 0.04
SPEECH_PEAK_RMS = 0.02
FRAME_SECONDS = 0.02


@dataclass(frozen=True)
class PcmReport:
    sample_rate: int
    channels: int
    sample_width_bytes: int
    frames: int
    duration_seconds: float
    content_sha256: str
    peak_fraction: float
    clip_fraction: float
    rms: float
    noise_floor_rms: float
    speech_peak_rms: float

    @property
    def clipped(self) -> bool:
        return self.clip_fraction > CLIP_FRACTION_LIMIT

    @property
    def silent(self) -> bool:
        return self.rms < SILENCE_RMS_LIMIT or self.speech_peak_rms < SPEECH_PEAK_RMS

    @property
    def noisy(self) -> bool:
        return self.noise_floor_rms > NOISE_FLOOR_LIMIT


def analyze_wav(path: Path) -> PcmReport:
    with wave.open(str(path), "rb") as handle:
        if handle.getcomptype() not in {"NONE", "not compressed"}:
            raise ValueError(f"{path} is not linear PCM")
        if handle.getsampwidth() != 2:
            raise ValueError(f"{path} must be 16-bit PCM")
        channels = handle.getnchannels()
        rate = handle.getframerate()
        frames = handle.getnframes()
        raw = handle.readframes(frames)
        if rate <= 0:
            raise ValueError(f"{path} has a non-positive sample rate")
        if len(raw) != frames * channels * 2:
            raise ValueError(f"{path} ends before the header's frame count")
    samples = array("h")
    samples.frombytes(raw)
    if sys.byteorder == "big":
        samples.byteswap()
    mono = _downmix(samples, channels) if channels > 1 else samples
    return PcmReport(
        sample_rate=rate,
        channels=channels,
        sample_width_bytes=2,
        frames=frames,
        duration_seconds=frames / rate,
        content_sha256=hashlib.sha256(raw).hexdigest(),
        peak_fraction=_peak(mono),
        clip_fraction=_clip_fraction(mono),
        rms=_rms(mono),
        noise_floor_rms=_percentile(_frame_rms(mono, rate), 0.10),
        speech_peak_rms=_percentile(_frame_rms(mono, rate), 0.95),
    )


def _downmix(samples: array, channels: int) -> array:
    mixed = array("h")
    for index in range(0, len(samples), channels):
        total = 0
        for channel in range(channels):
            total += samples[index + channel]
        mixed.append(max(-32768, min(32767, int(total / channels))))
    return mixed


def _peak(samples: array) -> float:
    if not samples:
        return 0.0
    return max(abs(value) for value in samples) / 32768.0


def _clip_fraction(samples: array) -> float:
    if not samples:
        return 0.0
    clipped = sum(1 for value in samples if abs(value) >= 32760)
    return clipped / len(samples)


def _rms(samples: array) -> float:
    if not samples:
        return 0.0
    energy = sum((value / 32768.0) ** 2 for value in samples)
    return (energy / len(samples)) ** 0.5


def _frame_rms(samples: array, sample_rate: int) -> list[float]:
    width = max(1, int(sample_rate * FRAME_SECONDS))
    frames = []
    for start in range(0, len(samples), width):
        chunk = samples[start : start + width]
        if chunk:
            frames.append(_rms(chunk))
    return frames or [0.0]


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))
    return ordered[index]
