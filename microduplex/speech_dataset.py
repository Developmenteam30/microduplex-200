"""Consented speech-clip checks for the MD-003 codec pilot.

This module does not create recordings, consent, or transcripts.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

from microduplex.manifest import Issue
from microduplex.speech_qc import MAX_DURATION_SECONDS, MIN_DURATION_SECONDS, analyze_wav


ALLOWED_LANGUAGES = ("hindi", "english", "hinglish")
ALLOWED_SCRIPTS = ("devanagari", "latin_hindi", "english", "hinglish")
ALLOWED_SPLITS = ("train", "validation", "test")
PILOT_SECONDS = {"hindi": 1800.0, "english": 1800.0, "hinglish": 1800.0}
HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def script_marks(text: str) -> tuple[bool, bool]:
    devanagari = any("\u0900" <= character <= "\u097f" for character in text)
    latin = any(character.isascii() and character.isalpha() for character in text)
    return devanagari, latin


def script_matches(language: str, script: str, text: str) -> bool:
    devanagari, latin = script_marks(text)
    if language == "hindi" and script == "devanagari":
        return devanagari and not latin
    if language == "hindi" and script == "latin_hindi":
        return latin and not devanagari
    if language == "english" and script == "english":
        return latin and not devanagari
    if language == "hinglish" and script == "hinglish":
        return latin
    return False


def validate_speech_entries(entries: list[dict], root: Path) -> dict:
    issues: list[Issue] = []
    usable = []
    seen_ids: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}
    speaker_home: dict[str, str] = {}
    for entry in entries:
        recording_id = entry.get("recording_id") if isinstance(entry.get("recording_id"), str) else None
        row_issues = _check_entry(entry, root, recording_id)
        content_hash = entry.get("_content_sha256")
        if isinstance(content_hash, str) and content_hash in seen_hashes:
            row_issues.append(Issue("duplicate_recording", f"Same audio bytes as {seen_hashes[content_hash]}", recording_id))
        elif isinstance(content_hash, str) and recording_id:
            seen_hashes[content_hash] = recording_id
        if recording_id and recording_id in seen_ids:
            row_issues.append(Issue("duplicate_recording", "recording_id is repeated", recording_id))
        elif recording_id:
            seen_ids[recording_id] = recording_id
        _check_speaker_split(entry, speaker_home, row_issues)
        issues.extend(row_issues)
        if not row_issues:
            usable.append({**entry, "content_sha256": content_hash, "duration_seconds": _duration_from_issues(entry, root)})
    return summarize(entries, usable, issues)


def _check_entry(entry: dict, root: Path, recording_id: str | None) -> list[Issue]:
    issues: list[Issue] = []
    consent = entry.get("consent_status")
    if consent != "approved":
        issues.append(Issue("consent_not_approved", "Recording consent is not approved", recording_id))
    language = entry.get("language")
    if language not in ALLOWED_LANGUAGES:
        issues.append(Issue("invalid_language", "Language must be hindi, english, or hinglish", recording_id))
    script = entry.get("script")
    transcript = entry.get("transcript")
    if script not in ALLOWED_SCRIPTS:
        issues.append(Issue("invalid_script", "Script metadata is missing or not a supported script", recording_id))
    elif not isinstance(transcript, str) or not transcript.strip():
        issues.append(Issue("invalid_script", "Transcript is required for script validation", recording_id))
    elif language in ALLOWED_LANGUAGES and not script_matches(language, script, transcript):
        issues.append(Issue("script_mismatch", f"Transcript does not match script {script}", recording_id))
    split = entry.get("split")
    if split not in ALLOWED_SPLITS:
        issues.append(Issue("invalid_split", "Split must be train, validation, or test", recording_id))
    issues.extend(_speaker_hash_issues(entry, recording_id))
    audio_path = entry.get("audio_path")
    if not isinstance(audio_path, str) or not audio_path:
        issues.append(Issue("unreadable_audio", "audio_path is missing", recording_id))
        return issues
    path = Path(audio_path)
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        issues.append(Issue("missing_file", f"Audio file does not exist: {path}", recording_id))
        return issues
    try:
        pcm = analyze_wav(path)
    except (wave_error(), EOFError, ValueError) as exc:
        issues.append(Issue("unreadable_audio", str(exc), recording_id))
        return issues
    entry["_content_sha256"] = pcm.content_sha256
    entry["_duration_seconds"] = pcm.duration_seconds
    if pcm.sample_rate != 24000 or entry.get("sample_rate") != 24000:
        issues.append(Issue("incorrect_sample_rate", f"Sample rate is {pcm.sample_rate}, required 24000", recording_id))
    if pcm.channels not in {1, 2}:
        issues.append(Issue("invalid_channels", f"{pcm.channels} channels are outside mono or stereo", recording_id))
    if pcm.clipped:
        issues.append(Issue("clipping", "Too many samples sit at full scale", recording_id))
    if pcm.silent:
        issues.append(Issue("silence", "The recording is silent or has no speech-level peak", recording_id))
    if pcm.noisy:
        issues.append(Issue("background_noise", "The quiet-frame level is above the noise gate", recording_id))
    if pcm.duration_seconds < MIN_DURATION_SECONDS or pcm.duration_seconds > MAX_DURATION_SECONDS:
        issues.append(Issue("invalid_duration", f"Duration {pcm.duration_seconds:.3f}s is outside {MIN_DURATION_SECONDS}-{MAX_DURATION_SECONDS}s", recording_id))
    return issues


def _speaker_hash_issues(entry: dict, recording_id: str | None) -> list[Issue]:
    issues = []
    hashes = []
    for key in ("speaker_hash", "speaker_a_hash", "speaker_b_hash"):
        value = entry.get(key)
        if value is None:
            continue
        if not isinstance(value, str) or HASH_RE.fullmatch(value) is None:
            issues.append(Issue("invalid_speaker_hash", f"{key} must be a lowercase SHA-256 hex digest", recording_id))
        else:
            hashes.append(value)
    if not hashes and not any(isinstance(entry.get(key), str) for key in ("speaker_hash", "speaker_a_hash", "speaker_b_hash")):
        issues.append(Issue("invalid_speaker_hash", "A speaker identity hash is required", recording_id))
    entry["_speaker_hashes"] = [value for value in hashes]
    return issues


def _check_speaker_split(entry: dict, speaker_home: dict[str, str], issues: list[Issue]) -> None:
    split = entry.get("split")
    if split not in ALLOWED_SPLITS:
        return
    for speaker_hash in entry.get("_speaker_hashes", []):
        previous = speaker_home.get(speaker_hash)
        if previous is not None and previous != split:
            issues.append(Issue("speaker_leakage", f"Speaker hash appears in {previous} and {split}", entry.get("recording_id")))
        else:
            speaker_home[speaker_hash] = split


def _duration_from_issues(entry: dict, root: Path) -> float:
    return float(entry.get("_duration_seconds") or 0.0)


def wave_error():
    import wave
    return wave.Error


def summarize(entries: list[dict], usable: list[dict], issues: list[Issue]) -> dict:
    # Recompute content hashes for usable rows from the stashed field.
    language_seconds = {language: 0.0 for language in ALLOWED_LANGUAGES}
    split_counts = {split: 0 for split in ALLOWED_SPLITS}
    speakers = set()
    for row in usable:
        language_seconds[row["language"]] += float(row.get("_duration_seconds") or row.get("duration_seconds") or 0.0)
        split_counts[row["split"]] += 1
        speakers.update(row.get("_speaker_hashes", []))
    reasons = Counter(issue.code for issue in issues)
    usable_seconds = sum(language_seconds.values())
    shortfalls = {
        language: max(0.0, PILOT_SECONDS[language] - language_seconds[language]) for language in ALLOWED_LANGUAGES
    }
    return {
        "experiment_id": "MD-003A",
        "training_started": False,
        "model_frozen": False,
        "recordings_seen": len(entries),
        "usable_recordings": len(usable),
        "usable_seconds": usable_seconds,
        "usable_minutes": usable_seconds / 60.0,
        "language_seconds": language_seconds,
        "language_minutes": {language: seconds / 60.0 for language, seconds in language_seconds.items()},
        "speaker_count": len(speakers),
        "consent_approved_usable": len(usable),
        "consent_rejected": sum(1 for issue in issues if issue.code == "consent_not_approved"),
        "splits": split_counts,
        "failed_reason_counts": dict(reasons),
        "issues": [issue.to_dict() for issue in issues],
        "pilot_target_seconds": PILOT_SECONDS,
        "pilot_shortfall_seconds": shortfalls,
        "ready_for_md003b": all(shortfall == 0.0 for shortfall in shortfalls.values()) and len(usable) > 0,
        "c1_noise_loss_used_as_evidence": False,
    }


def load_directory(manifest: Path | None, root: Path) -> list[dict]:
    if manifest is None or not manifest.is_file():
        return []
    from microduplex.manifest import load_manifest

    return load_manifest(manifest)


def speaker_hash(label: str) -> str:
    """Hash a caller-supplied label. Tests use this; the dataset does not invent people."""
    return hashlib.sha256(label.encode("utf-8")).hexdigest()
