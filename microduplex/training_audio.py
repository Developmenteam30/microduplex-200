"""Deterministic checks for a two-channel synthetic fixture. Missing channels are not invented."""

from __future__ import annotations

import array
import wave
from pathlib import Path

from microduplex.md014_quality import inspect_wav


def prepare_pair(user_path: Path, companion_path: Path) -> dict:
    user = inspect_wav(Path(user_path))
    companion = inspect_wav(Path(companion_path))
    issues = []
    for name, report in (("user", user), ("companion", companion)):
        if not report.get("ok"):
            issues.append(f"{name}:{','.join(report.get('issues') or ['unreadable'])}")
    if user.get("frames") != companion.get("frames"):
        issues.append("channel_length_mismatch")
    if user.get("sample_rate") != companion.get("sample_rate"):
        issues.append("channel_rate_mismatch")
    return {
        "sample_rate": 24000,
        "channels_expected": 2,
        "user": {key: user.get(key) for key in ("sample_rate", "frames", "duration_seconds", "channels")},
        "companion": {key: companion.get(key) for key in ("sample_rate", "frames", "duration_seconds", "channels")},
        "synchronized": "channel_length_mismatch" not in issues and "channel_rate_mismatch" not in issues,
        "issues": issues,
        "real_conversation": False,
        "processing_history": ["inspect_wav_read_only"],
    }


def write_stereo_tone(path: Path, *, frames: int = 2400, left: int = 1000, right: int = -1000, rate: int = 24000) -> None:
    samples = array.array("h")
    for _ in range(frames):
        samples.append(left)
        samples.append(right)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())
