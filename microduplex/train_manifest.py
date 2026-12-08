"""Duplex manifest checks. FLEURS rows are inventoried and are not turned into labels."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

LANGUAGES = ("hindi", "english", "hinglish")
SPLITS = ("train", "validation", "test")
JOINT_LABELS = (
    "codes",
    "user_activity",
    "companion_activity",
    "turn",
    "overlap",
    "interruption",
    "backchannel",
)
SAMPLE_RATE = 24000


def screen_row(row: dict, *, allow_synthetic: bool = False) -> list[str]:
    issues = []
    source = row.get("source")
    if source == "synthetic" and not allow_synthetic:
        issues.append("synthetic_not_trainable")
    if source not in {"recording", "synthetic"}:
        issues.append("unknown_source")
    if row.get("split") not in SPLITS:
        issues.append("bad_split")
    if row.get("language") not in LANGUAGES:
        issues.append("bad_language")
    if int(row.get("sample_rate") or 0) != SAMPLE_RATE:
        issues.append("sample_rate")
    if int(row.get("channels") or 0) != 2:
        issues.append("not_two_channel")
    if not row.get("user_speaker") or not row.get("companion_speaker"):
        issues.append("missing_speaker")
    if row.get("user_speaker") and row.get("user_speaker") == row.get("companion_speaker"):
        issues.append("same_speaker_both_channels")
    if row.get("consent_status") != "approved" or row.get("withdrawal_status") != "active":
        issues.append("consent")
    if not row.get("consent_id") or row.get("consent_id") in {"template", "example", "synthetic"}:
        issues.append("consent_id")
    labels = row.get("labels")
    if not isinstance(labels, dict):
        issues.append("labels")
    else:
        for name in JOINT_LABELS:
            if labels.get(name) is not True:
                issues.append(f"label_missing:{name}")
            elif labels.get(name) is not True and labels.get(name) is not False:
                issues.append(f"label_not_bool:{name}")
    return issues


def speaker_leaks(rows: list[dict]) -> list[dict]:
    by_speaker = defaultdict(set)
    by_recording = defaultdict(set)
    for row in rows:
        split = row.get("split")
        for key in ("user_speaker", "companion_speaker"):
            speaker = row.get(key)
            if speaker:
                by_speaker[speaker].add(split)
        recording = row.get("recording_id")
        if recording:
            by_recording[recording].add(split)
    leaks = []
    for speaker, splits in sorted(by_speaker.items()):
        if "train" in splits and splits & {"validation", "test"}:
            leaks.append({"kind": "speaker", "id": speaker, "splits": sorted(splits)})
    for recording, splits in sorted(by_recording.items()):
        if len(splits) > 1:
            leaks.append({"kind": "recording", "id": recording, "splits": sorted(splits)})
    return leaks


def accept_training_rows(rows: list[dict], *, allow_synthetic: bool = False) -> dict:
    accepted = []
    rejected = []
    for row in rows:
        issues = screen_row(row, allow_synthetic=allow_synthetic)
        if issues:
            rejected.append({"recording_id": row.get("recording_id"), "issues": issues})
        else:
            accepted.append(row)
    leaks = speaker_leaks(accepted)
    leaked_ids = {item["id"] for item in leaks}
    clean = []
    for row in accepted:
        speakers = {row.get("user_speaker"), row.get("companion_speaker"), row.get("recording_id")}
        if speakers & leaked_ids:
            rejected.append({"recording_id": row.get("recording_id"), "issues": ["leak"]})
        else:
            clean.append(row)
    return {
        "accepted": len(clean),
        "rejected": rejected,
        "leaks": leaks,
        "rows": clean,
    }


def _count_jsonl(path: Path) -> dict:
    counts = Counter()
    durations = Counter()
    rows = 0
    hinglish = 0
    if not path.is_file():
        return {"present": False, "rows": 0, "counts": {}, "durations": {}, "hinglish_rows": 0}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows += 1
        language = row.get("language")
        split = row.get("original_split")
        usable = bool(row.get("usable"))
        counts[(language, split, usable)] += 1
        if language == "hinglish":
            hinglish += 1
        if usable and row.get("duration_seconds") is not None:
            durations[(language, split)] += float(row["duration_seconds"])
    return {
        "present": True,
        "rows": rows,
        "counts": {f"{language}|{split}|usable={usable}": count for (language, split, usable), count in sorted(counts.items())},
        "duration_seconds": {f"{language}|{split}": round(seconds, 3) for (language, split), seconds in sorted(durations.items())},
        "hinglish_rows": hinglish,
    }


def inventory(root: Path) -> dict:
    fleurs = root / "datasets" / "external" / "fleurs"
    train = _count_jsonl(fleurs / "manifest.jsonl")
    evaluation = _count_jsonl(fleurs / "eval_manifest.jsonl")
    processed = root / "datasets" / "processed" / "fleurs"
    wavs = sum(1 for _ in processed.rglob("*.wav")) if processed.is_dir() else 0
    consent = json.loads((root / "datasets" / "collection" / "consent_review.json").read_text(encoding="utf-8"))
    readiness_path = root / "reports" / "md003a3_readiness.json"
    readiness = json.loads(readiness_path.read_text(encoding="utf-8")) if readiness_path.is_file() else {}
    hold_text = (root / "docs" / "MD003A5_PROJECT_HOLD.md").read_text(encoding="utf-8")
    matrix = {
        "fleurs_hindi_read_speech": _status(train, evaluation, "hindi"),
        "fleurs_english_read_speech": _status(train, evaluation, "english"),
        "hinglish_conversational": "BLOCKED",
        "consented_recordings": "BLOCKED",
        "two_channel_shared_clock": "BLOCKED",
        "overlap_labels": "BLOCKED",
        "interruption_labels": "BLOCKED",
        "backchannel_labels": "BLOCKED",
        "teacher_checkpoint": "BLOCKED",
        "project_hold": "BLOCKED" if "PROJECT_HOLD" in hold_text else "PARTIAL",
    }
    return {
        "fleurs_train": train,
        "fleurs_eval": evaluation,
        "processed_wavs": wavs,
        "licence_record_present": (fleurs / "LICENCE_RECORD.txt").is_file(),
        "consent_approved": bool(consent.get("approved")),
        "consent_version": consent.get("consent_version"),
        "usable_minutes_record": readiness.get("language_minutes", {}),
        "usable_recordings": readiness.get("usable_recordings", 0),
        "recruitment_started": readiness.get("recruitment_started", None),
        "matrix": matrix,
        "joint_training_rows": 0,
        "note": "FLEURS counts are read-speech rows already on disk. They are not duplex labels and were not downloaded by this run.",
    }


def _status(train: dict, evaluation: dict, language: str) -> str:
    usable = 0
    for blob in (train, evaluation):
        for key, count in blob.get("counts", {}).items():
            if key.startswith(f"{language}|") and key.endswith("usable=True"):
                usable += count
    if usable > 0:
        return "PARTIAL"
    return "BLOCKED"
