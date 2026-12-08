"""External licensed-audio preparation.

This module does not create participant consent and does not accept an uncleared dataset.
Resampling changes the sample rate. It is not a claim that the audio got better.
"""

from __future__ import annotations

import hashlib
import struct
import wave
from array import array
from pathlib import Path


TARGET_RATE = 24000
BLOCKED_DATASETS = frozenset({
    "common-voice",
    "common-voice-scripted-27-hindi",
    "human-1",
    "moshi",
    "kathbath",
    "kathbath-hindi",
    "shrutilipi",
    "shrutilipi-hindi",
    "agarwalayushi-hinglish",
})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resample_linear(samples: list[float], source_rate: int, target_rate: int = TARGET_RATE) -> list[float]:
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    if len(samples) == 0:
        return []
    if source_rate == target_rate:
        return list(samples)
    target_length = max(1, int(round(len(samples) * target_rate / source_rate)))
    if len(samples) == 1 or target_length == 1:
        return [samples[0]] * target_length
    scale = (len(samples) - 1) / (target_length - 1)
    output = []
    last = len(samples) - 1
    for index in range(target_length):
        position = index * scale
        left = int(position)
        right = min(left + 1, last)
        weight = position - left
        output.append(samples[left] * (1.0 - weight) + samples[right] * weight)
    return output


def conversion_method() -> str:
    try:
        import audioop  # noqa: F401
    except ModuleNotFoundError:
        return "linear-interpolation"
    return "audioop.ratecv"


def convert_pcm16_rate(payload: bytes, source_rate: int, target_rate: int = TARGET_RATE) -> bytes:
    """Linear rate change. This does not improve the source."""
    if source_rate == target_rate:
        return payload
    try:
        import audioop
    except ModuleNotFoundError:
        count = len(payload) // 2
        samples = [value / 32768.0 for value in struct.unpack("<" + "h" * count, payload)]
        converted = resample_linear(samples, source_rate, target_rate)
        return struct.pack("<" + "h" * len(converted), *[
            max(-32768, min(32767, int(round(sample * 32767.0)))) for sample in converted
        ])
    converted, _state = audioop.ratecv(payload, 2, 1, source_rate, target_rate, None)
    return converted


def write_pcm16_wav(path: Path, samples: list[float], sample_rate: int = TARGET_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = array("h")
    for sample in samples:
        clipped = max(-1.0, min(1.0, sample))
        pcm.append(int(round(clipped * 32767.0)))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def local_split_for_speaker(speaker_id: str | None, seen: dict[str, str], split: str) -> str | None:
    """Return the split for a published speaker id.

    A missing id is not guessed from the audio. The same id cannot enter two splits.
    """
    if speaker_id is None or speaker_id == "":
        return None
    previous = seen.get(speaker_id)
    if previous is not None and previous != split:
        raise ValueError(f"speaker {speaker_id} is already in {previous}")
    seen[speaker_id] = split
    return split


def provenance_allows_download(record: dict) -> list[str]:
    issues = []
    dataset_id = str(record.get("dataset_id") or "")
    if dataset_id in BLOCKED_DATASETS or dataset_id.split("/")[0] in BLOCKED_DATASETS:
        issues.append("dataset_blocked")
    if record.get("licence_name") != "CC-BY-4.0":
        issues.append("licence_not_cc_by_4")
    if not isinstance(record.get("revision"), str) or len(record.get("revision", "")) < 7:
        issues.append("revision_missing")
    if not isinstance(record.get("source_url"), str) or not record["source_url"].startswith("https://"):
        issues.append("source_url_missing")
    if not isinstance(record.get("licence_evidence_url"), str) or not record["licence_evidence_url"].startswith("https://"):
        issues.append("licence_evidence_missing")
    if record.get("upstream_recorded") is not True:
        issues.append("upstream_not_recorded")
    if record.get("split") != "train":
        issues.append("split_not_train")
    if record.get("consent_record_id") or record.get("consent_status"):
        issues.append("participant_consent_fields_not_accepted")
    return issues
