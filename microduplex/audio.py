"""WAV metadata inspection using the Python standard library."""

from __future__ import annotations

import wave
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class WavInfo:
    path: str
    sample_rate: int
    channels: int
    sample_width_bytes: int
    frames: int
    duration_seconds: float
    compression_type: str

    def to_dict(self) -> dict:
        return asdict(self)


def inspect_wav(path: Path) -> WavInfo:
    """Read header metadata from a PCM WAV file. Audio samples are not uploaded."""
    with wave.open(str(path), "rb") as handle:
        frames = handle.getnframes()
        sample_rate = handle.getframerate()
        if sample_rate <= 0:
            raise ValueError(f"{path} has a non-positive sample rate")
        return WavInfo(
            path=str(path),
            sample_rate=sample_rate,
            channels=handle.getnchannels(),
            sample_width_bytes=handle.getsampwidth(),
            frames=frames,
            duration_seconds=frames / sample_rate,
            compression_type=handle.getcomptype(),
        )
