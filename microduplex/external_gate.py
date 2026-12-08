"""Licensed-external dataset gate.

This gate does not read or change the participant-consent hold.
A passing external record does not authorize recruitment or participant training.
"""

from __future__ import annotations

PINNED_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
AUDIO_LICENCE = "CC-BY-4.0"
OFFICIAL_SPLITS = ("train", "validation", "test")
PUBLISHED_FIELDS = (
    "id",
    "num_samples",
    "path",
    "audio",
    "transcription",
    "raw_transcription",
    "gender",
    "lang_id",
    "language",
    "lang_group_id",
)


def evaluate_external_gate(evidence: dict) -> dict:
    issues: list[str] = []
    if evidence.get("dataset_id") != "google/fleurs":
        issues.append("dataset_not_fleurs")
    if evidence.get("revision") != PINNED_REVISION:
        issues.append("revision_mismatch")
    if evidence.get("audio_licence") != AUDIO_LICENCE:
        issues.append("audio_licence")
    if not str(evidence.get("audio_licence_evidence_url") or "").startswith("https://"):
        issues.append("audio_licence_evidence")
    if not str(evidence.get("attribution") or "").strip():
        issues.append("attribution_missing")
    if evidence.get("text_licence_separated") is not True:
        issues.append("text_licence_not_separated")
    if evidence.get("text_used") is True:
        issues.append("text_used_without_separate_review")
    if evidence.get("audio_validation_passed") is not True:
        issues.append("audio_validation")
    counts = evidence.get("splits") if isinstance(evidence.get("splits"), dict) else {}
    for split in OFFICIAL_SPLITS:
        count = counts.get(split)
        if not isinstance(count, int) or count <= 0:
            issues.append(f"missing_split:{split}")
    if evidence.get("claims_speaker_independent") is True and not evidence.get("speaker_id_field"):
        issues.append("speaker_independence_overclaimed")
    if evidence.get("consent_record_id") or evidence.get("consent_status"):
        issues.append("participant_fields")
    return {
        "gate": "licensed_external",
        "ready": not issues,
        "issues": issues,
        "opens_participant_gate": False,
        "training_started": False,
    }


def container_split(container_name: str) -> str | None:
    for split in OFFICIAL_SPLITS:
        if container_name.startswith(split + "-"):
            return split
    return None


def split_integrity(rows: list[dict]) -> dict:
    """Official split labels stay put. Missing speaker ids are not invented."""
    issues: list[str] = []
    seen: dict[tuple[str, str], str] = {}
    for row in rows:
        official = row.get("original_split")
        local = row.get("local_split")
        container = str(row.get("source_container") or "")
        named = container_split(container)
        if official not in OFFICIAL_SPLITS or local != official or (named is not None and named != official):
            issues.append("split_reassigned")
        key = (str(row.get("config")), str(row.get("source_filename")))
        previous = seen.get(key)
        if previous is not None and previous != official:
            issues.append("file_in_two_splits")
        seen[key] = str(official)
        if row.get("speaker_pseudonym") not in (None, ""):
            issues.append("invented_speaker")
    return {
        "speaker_independence": "unknown",
        "speaker_id_field": None,
        "published_fields": list(PUBLISHED_FIELDS),
        "issues": sorted(set(issues)),
    }
