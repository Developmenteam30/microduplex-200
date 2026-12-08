"""Conversation-manifest schema and validation.

Manifests describe recordings. This module never creates consent, audio, or labels.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from microduplex.audio import inspect_wav


ALLOWED_LANGUAGES = frozenset({"hindi", "english", "hinglish"})
ALLOWED_SPLITS = frozenset({"train", "validation", "test"})
ALLOWED_CONSENT = frozenset({"approved", "pending", "denied", "unknown"})
SEGMENT_FIELDS = ("overlap_segments", "interruption_segments", "backchannel_segments")

REQUIRED_FIELDS = (
    "recording_id",
    "audio_path",
    "sample_rate",
    "language",
    "speaker_a_channel",
    "speaker_b_channel",
    "transcript_a",
    "transcript_b",
    "overlap_segments",
    "interruption_segments",
    "backchannel_segments",
    "consent_status",
    "split",
)


@dataclass
class Issue:
    code: str
    message: str
    recording_id: str | None = None

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "recording_id": self.recording_id}


@dataclass
class ValidationReport:
    issues: list[Issue] = field(default_factory=list)
    recordings_checked: int = 0

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "recordings_checked": self.recordings_checked,
            "issue_count": len(self.issues),
            "issues": [issue.to_dict() for issue in self.issues],
        }


def load_manifest(path: Path) -> list[dict]:
    """Load a JSON list or JSONL manifest."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    payload = json.loads(text)
    if isinstance(payload, dict) and "recordings" in payload:
        payload = payload["recordings"]
    if not isinstance(payload, list):
        raise ValueError("Manifest must be a list or a JSONL file")
    return payload


def validate_manifest(
    entries: list[dict],
    root: Path,
    *,
    expected_sample_rate: int = 24000,
    inspect_audio: bool = True,
) -> ValidationReport:
    report = ValidationReport(recordings_checked=len(entries))
    seen_ids: dict[str, str] = {}
    speakers_by_split: dict[str, set[str]] = {split: set() for split in ALLOWED_SPLITS}
    speaker_home: dict[str, str] = {}

    for entry in entries:
        recording_id = entry.get("recording_id")
        recording_label = recording_id if isinstance(recording_id, str) else None
        _require_fields(entry, recording_label, report)
        split = entry.get("split")
        if split not in ALLOWED_SPLITS:
            report.issues.append(Issue("invalid_split", f"Split must be one of {sorted(ALLOWED_SPLITS)}", recording_label))
        language = entry.get("language")
        if language not in ALLOWED_LANGUAGES:
            report.issues.append(Issue("missing_or_invalid_language", f"Language must be one of {sorted(ALLOWED_LANGUAGES)}", recording_label))
        consent = entry.get("consent_status")
        if consent not in ALLOWED_CONSENT:
            report.issues.append(Issue("invalid_consent", "consent_status is missing or not in the allowed set", recording_label))
        elif consent != "approved":
            report.issues.append(Issue("consent_not_approved", "Only consent_status=approved can enter a split", recording_label))

        if isinstance(recording_id, str):
            previous = seen_ids.get(recording_id)
            if previous is not None:
                report.issues.append(Issue("duplicate_recording_id", f"recording_id already used in split {previous}", recording_id))
            elif isinstance(split, str):
                seen_ids[recording_id] = split

        duration = _validate_audio(entry, root, expected_sample_rate, inspect_audio, recording_label, report)
        for name in SEGMENT_FIELDS:
            _validate_segments(entry.get(name), name, duration, recording_label, report)
        if isinstance(split, str) and split in ALLOWED_SPLITS:
            _collect_speakers(entry, split, speakers_by_split, speaker_home, report)
    return report


def _require_fields(entry: dict, recording_id: str | None, report: ValidationReport) -> None:
    for name in REQUIRED_FIELDS:
        if name not in entry:
            report.issues.append(Issue("missing_field", f"Missing field {name}", recording_id))


def _validate_audio(entry, root, expected_sample_rate, inspect_audio, recording_id, report) -> float | None:
    channel_a = entry.get("speaker_a_channel")
    channel_b = entry.get("speaker_b_channel")
    if not _valid_channel(channel_a) or not _valid_channel(channel_b) or channel_a == channel_b:
        report.issues.append(Issue("invalid_channel", "Speaker channels must be distinct integers 0 or 1", recording_id))
    sample_rate = entry.get("sample_rate")
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool):
        report.issues.append(Issue("invalid_sample_rate", "sample_rate must be an integer", recording_id))
    elif sample_rate != expected_sample_rate:
        report.issues.append(
            Issue("incorrect_sample_rate", f"sample_rate {sample_rate} does not match expected {expected_sample_rate}", recording_id)
        )
    audio_path = entry.get("audio_path")
    if not isinstance(audio_path, str) or not audio_path:
        report.issues.append(Issue("missing_file", "audio_path is missing", recording_id))
        return None
    path = Path(audio_path)
    if not path.is_absolute():
        path = root / path
    if not inspect_audio:
        return None
    if not path.is_file():
        report.issues.append(Issue("missing_file", f"Audio file does not exist: {path}", recording_id))
        return None
    try:
        info = inspect_wav(path)
    except (wave_error(), EOFError, ValueError) as exc:
        report.issues.append(Issue("unreadable_audio", str(exc), recording_id))
        return None
    if isinstance(sample_rate, int) and not isinstance(sample_rate, bool) and info.sample_rate != sample_rate:
        report.issues.append(
            Issue("incorrect_sample_rate", f"File sample rate {info.sample_rate} does not match manifest {sample_rate}", recording_id)
        )
    if isinstance(channel_a, int) and isinstance(channel_b, int) and max(channel_a, channel_b) >= info.channels:
        report.issues.append(Issue("invalid_channel", f"Channel index is outside the file's {info.channels} channel(s)", recording_id))
    return info.duration_seconds


def wave_error():
    import wave
    return wave.Error


def _valid_channel(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value in {0, 1}


def _validate_segments(segments, field_name: str, duration: float | None, recording_id: str | None, report: ValidationReport) -> None:
    if not isinstance(segments, list):
        report.issues.append(Issue("invalid_timestamp", f"{field_name} must be a list", recording_id))
        return
    for segment in segments:
        if not isinstance(segment, dict):
            report.issues.append(Issue("invalid_timestamp", f"{field_name} entries must be objects", recording_id))
            continue
        start = segment.get("start")
        end = segment.get("end")
        if not _non_negative_number(start) or not _non_negative_number(end) or end <= start:
            report.issues.append(Issue("invalid_timestamp", f"{field_name} needs start >= 0 and end > start", recording_id))
            continue
        if duration is not None and end > duration + 0.001:
            report.issues.append(Issue("invalid_timestamp", f"{field_name} ends after the audio duration", recording_id))


def _non_negative_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def _collect_speakers(entry, split: str, speakers_by_split: dict[str, set[str]], speaker_home: dict[str, str], report: ValidationReport) -> None:
    raw_ids = []
    for key in ("speaker_a_id", "speaker_b_id"):
        value = entry.get(key)
        if value is not None:
            if not isinstance(value, str) or not value:
                report.issues.append(Issue("invalid_speaker", f"{key} must be a non-empty string when present", entry.get("recording_id")))
            else:
                raw_ids.append(value)
    for speaker_id in entry.get("speaker_ids", []) or []:
        if isinstance(speaker_id, str) and speaker_id:
            raw_ids.append(speaker_id)
    for speaker_id in raw_ids:
        previous = speaker_home.get(speaker_id)
        if previous is not None and previous != split:
            report.issues.append(
                Issue("speaker_leakage", f"Speaker {speaker_id} appears in {previous} and {split}", entry.get("recording_id"))
            )
        else:
            speaker_home[speaker_id] = split
            speakers_by_split[split].add(speaker_id)
