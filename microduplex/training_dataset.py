"""Dataset rows for a future approved corpus. Real rows are denied. Synthetic fixtures are labeled as such."""

from __future__ import annotations

SYNTHETIC_PROVENANCE = "md016-synthetic-fixture"
SYNTHETIC_AUTHORIZATION = "md016-synthetic-only"
LANGUAGES = {"hindi", "english", "hinglish"}

REQUIRED = (
    "dataset_id",
    "provenance",
    "licence_reference",
    "commercial_use_reference",
    "consent_reference",
    "session_id",
    "speaker_ids",
    "language",
    "channel_ids",
    "sample_rate",
    "duration_seconds",
    "annotation_status",
    "overlap_status",
    "interruption_status",
    "backchannel_status",
    "processing_history",
    "codec_target_space",
)


def validate_row(row: dict, *, synthetic_only: bool) -> list[str]:
    issues = []
    for field in REQUIRED:
        if row.get(field) in (None, "", []):
            issues.append(f"missing:{field}")
    if row.get("provenance") in (None, "", "unknown"):
        issues.append("missing_provenance")
    if row.get("codec_target_space") == "mimi":
        issues.append("mimi_ids_are_not_encodec")
    if row.get("language") not in LANGUAGES:
        issues.append("language")
    if int(row.get("sample_rate") or 0) != 24000:
        issues.append("sample_rate")
    channels = row.get("channel_ids")
    if channels != [0, 1]:
        issues.append("channels")
    if synthetic_only:
        if row.get("provenance") != SYNTHETIC_PROVENANCE:
            issues.append("not_synthetic")
        if row.get("consent_reference") != SYNTHETIC_AUTHORIZATION:
            issues.append("synthetic_authorization")
        if row.get("commercial_use_reference") != "not_applicable_synthetic":
            issues.append("commercial_use")
        if row.get("real_participant") is True:
            issues.append("participant_record")
    return issues


def synthetic_row(**overrides) -> dict:
    row = {
        "dataset_id": "md016-synthetic",
        "provenance": SYNTHETIC_PROVENANCE,
        "licence_reference": "not_a_corpus",
        "commercial_use_reference": "not_applicable_synthetic",
        "consent_reference": SYNTHETIC_AUTHORIZATION,
        "session_id": "synthetic-session",
        "speaker_ids": ["synthetic-a", "synthetic-b"],
        "language": "hinglish",
        "channel_ids": [0, 1],
        "sample_rate": 24000,
        "duration_seconds": 0.1,
        "annotation_status": "explicit_fixture",
        "overlap_status": "unlabeled",
        "interruption_status": "unlabeled",
        "backchannel_status": "unlabeled",
        "processing_history": ["synthetic_tone"],
        "codec_target_space": "encodec",
        "real_participant": False,
        "real_conversation": False,
    }
    row.update(overrides)
    return row


def load_for_training(rows: list[dict], authorization: dict) -> dict:
    """Real training entry. The authorization report must already be ALLOW, which this milestone does not produce."""
    if authorization.get("decision") != "ALLOW" or authorization.get("training_authorized") is not True:
        return {"accepted": [], "rejected": len(rows), "decision": "DENY"}
    return {"accepted": [], "rejected": len(rows), "decision": "DENY"}
