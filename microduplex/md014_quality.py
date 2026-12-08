"""Manifest and audio checks for a future conversational corpus.

These functions read a caller-supplied path. They do not rewrite audio and they
do not accept the project consent draft as an approval.
"""

from __future__ import annotations

import hashlib
import wave
from pathlib import Path

REQUIRED_FIELDS = (
    "conversation_id",
    "recording_id",
    "speaker_id",
    "channel_id",
    "sample_rate",
    "bit_depth",
    "duration",
    "language",
    "device",
    "recording_environment",
    "provenance_reference",
    "consent_reference",
    "recording_timestamp",
    "split",
    "user_audio_path",
    "companion_audio_path",
    "segments",
)
LANGUAGES = {"hindi", "english", "hinglish"}
SPLITS = {"train", "validation", "test"}
EVENT_TYPES = {
    "SPEECH",
    "SILENCE",
    "BACKCHANNEL",
    "INTERRUPTION",
    "OVERLAP",
    "LAUGHTER",
    "NON_SPEECH_VOCALIZATION",
}
PLACEHOLDER_CONSENT = {"", "template", "example", "synthetic", "draft"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_wav(path: Path) -> dict:
    """Header and sample checks. The file is opened read-only."""
    path = Path(path)
    report = {"path": str(path), "ok": False, "issues": []}
    if not path.is_file() or path.stat().st_size == 0:
        report["issues"].append("empty_or_missing")
        return report
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            rate = handle.getframerate()
            width = handle.getsampwidth()
            frames = handle.getnframes()
            raw = handle.readframes(frames)
    except (wave.Error, EOFError) as exc:
        report["issues"].append(f"corrupt:{type(exc).__name__}")
        return report
    duration = frames / rate if rate else 0.0
    report.update(
        {
            "channels": channels,
            "sample_rate": rate,
            "bit_depth": width * 8,
            "frames": frames,
            "duration_seconds": duration,
        }
    )
    if duration <= 0:
        report["issues"].append("empty_recording")
    if rate != 24000:
        report["issues"].append("sample_rate")
    if channels < 2:
        report["issues"].append("not_multichannel")
    if width == 2 and frames and channels:
        import array

        samples = array.array("h")
        samples.frombytes(raw[: len(raw) - (len(raw) % 2)])
        if samples:
            peak = max(abs(value) for value in samples)
            mean_sq = sum(value * value for value in samples) / len(samples)
            report["peak_abs"] = peak
            report["rms"] = mean_sq ** 0.5
            if peak >= 32767:
                report["issues"].append("clipping")
            if report["rms"] < 20:
                report["issues"].append("silence")
            if channels == 2:
                left = samples[0::2]
                right = samples[1::2]
                if list(left) == list(right):
                    report["issues"].append("channels_identical")
    report["ok"] = not report["issues"]
    return report


def check_record(row: dict, *, consent_approved: bool) -> list[str]:
    issues = []
    for field in REQUIRED_FIELDS:
        if row.get(field) in (None, "", []):
            issues.append(f"missing:{field}")
    if row.get("language") not in LANGUAGES:
        issues.append("language")
    if row.get("split") not in SPLITS:
        issues.append("split")
    if int(row.get("sample_rate") or 0) != 24000:
        issues.append("sample_rate")
    if float(row.get("duration") or 0) <= 0:
        issues.append("duration")
    if row.get("provenance_reference") in (None, "", "mixed_unrelated", "simulated"):
        issues.append("provenance")
    consent = str(row.get("consent_reference") or "")
    if consent.strip().lower() in PLACEHOLDER_CONSENT or not consent_approved:
        issues.append("consent_reference")
    speakers = row.get("speaker_id")
    if isinstance(speakers, (list, tuple)) and len(set(speakers)) < 2:
        issues.append("speaker_consistency")
    if row.get("user_speaker") and row.get("user_speaker") == row.get("companion_speaker"):
        issues.append("speaker_consistency")
    issues.extend(_segments(row.get("segments") or []))
    return issues


def _segments(segments: list) -> list[str]:
    issues = []
    last_end = -1.0
    for segment in segments:
        if not isinstance(segment, dict):
            issues.append("segment_type")
            continue
        start = segment.get("start")
        end = segment.get("end")
        if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
            issues.append("timestamp_type")
            continue
        if end < start:
            issues.append("timestamp_order")
        if (
            start < last_end
            and segment.get("event_type") == "SPEECH"
            and segment.get("speaker")
            and segment.get("speaker") == segment.get("previous_speaker")
        ):
            issues.append("speaker_self_overlap")
        last_end = max(last_end, float(end))
        if segment.get("event_type") not in EVENT_TYPES:
            issues.append("event_type")
        if segment.get("language") not in LANGUAGES | {None, "unintelligible"}:
            issues.append("segment_language")
    return issues


def split_leaks(rows: list[dict]) -> list[dict]:
    seen: dict[str, set[str]] = {}
    leaks = []
    recordings: dict[str, set[str]] = {}
    for row in rows:
        split = row.get("split")
        recording = row.get("recording_id")
        if recording:
            recordings.setdefault(recording, set()).add(split)
        speakers = row.get("speaker_id")
        if isinstance(speakers, str):
            speakers = [speakers]
        for speaker in speakers or []:
            seen.setdefault(speaker, set()).add(split)
    for speaker, splits in sorted(seen.items()):
        if "train" in splits and splits & {"validation", "test"}:
            leaks.append({"kind": "speaker", "id": speaker, "splits": sorted(splits)})
    for recording, splits in sorted(recordings.items()):
        if len(splits) > 1:
            leaks.append({"kind": "recording", "id": recording, "splits": sorted(splits)})
    return leaks


def duplicate_ids(rows: list[dict]) -> list[str]:
    seen = set()
    duplicates = []
    for row in rows:
        key = (row.get("conversation_id"), row.get("recording_id"))
        if key in seen:
            duplicates.append(str(key))
        seen.add(key)
    return duplicates
