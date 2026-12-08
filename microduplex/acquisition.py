"""Consent workflow checks for MD-003A2.

These checks run after the MD-003A speech gates. They do not relax them.
This module does not create recordings, signatures, or consent decisions.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from microduplex.manifest import Issue
from microduplex.speech_dataset import summarize, validate_speech_entries


CONSENT_VERSION = "md003a2-draft-1"
PERMITTED_USE = ["md003_codec_research"]
SPEAKER_HASH_METHOD = "sha256-pseudonym"
CONSENT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{5,63}$")
PLACEHOLDER_IDS = frozenset({"template", "todo", "example", "placeholder", "changeme", "tbd", "draft", "fabricated", "fake"})
TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
FORBIDDEN_KEYS = (
    "speaker_name",
    "legal_name",
    "email",
    "phone",
    "date_of_birth",
    "address",
    "government_id",
)


def check_acquisition_metadata(entry: dict) -> list[Issue]:
    recording_id = entry.get("recording_id") if isinstance(entry.get("recording_id"), str) else None
    issues: list[Issue] = []
    for key in FORBIDDEN_KEYS:
        if key in entry:
            issues.append(Issue("raw_identity", f"{key} must not be stored in the manifest", recording_id))
    consent_id = entry.get("consent_record_id")
    if not isinstance(consent_id, str) or CONSENT_ID_RE.fullmatch(consent_id) is None or consent_id in PLACEHOLDER_IDS:
        issues.append(Issue("invalid_consent_record", "A real consent record id is required", recording_id))
    if entry.get("consent_version") != CONSENT_VERSION:
        issues.append(Issue("consent_version_mismatch", f"consent_version must be {CONSENT_VERSION}", recording_id))
    if not _valid_timestamp(entry.get("consent_timestamp")):
        issues.append(Issue("invalid_consent_timestamp", "consent_timestamp must be a UTC time like 2026-12-02T12:00:00Z", recording_id))
    if entry.get("permitted_use") != PERMITTED_USE:
        issues.append(Issue("permitted_use_mismatch", "permitted_use must be md003_codec_research only", recording_id))
    if entry.get("speaker_hash_method") != SPEAKER_HASH_METHOD:
        issues.append(Issue("invalid_speaker_hash_method", "speaker_hash_method must be sha256-pseudonym", recording_id))
    prompt_id = entry.get("prompt_id")
    if not isinstance(prompt_id, str) or not prompt_id.strip() or prompt_id.strip().lower() in PLACEHOLDER_IDS:
        issues.append(Issue("invalid_prompt", "prompt_id must name the collection prompt that was used", recording_id))
    withdrawal = entry.get("withdrawal_status")
    if withdrawal == "withdrawn":
        issues.append(Issue("consent_withdrawn", "Withdrawn consent removes the recording from the usable set", recording_id))
    elif withdrawal != "active":
        issues.append(Issue("invalid_withdrawal_status", "withdrawal_status must be active", recording_id))
    if entry.get("deletion_status") not in (None, "retained"):
        issues.append(Issue("recording_not_retained", "A deleted recording cannot stay in the usable set", recording_id))
    return issues


def validate_acquisition_entries(entries: list[dict], root: Path) -> dict:
    speech = validate_speech_entries(entries, root)
    extra = [issue for entry in entries for issue in check_acquisition_metadata(entry)]
    blocked = {issue["recording_id"] for issue in speech["issues"]}
    blocked.update(issue.recording_id for issue in extra)
    usable = []
    for entry in entries:
        recording_id = entry.get("recording_id")
        if isinstance(recording_id, str) and recording_id not in blocked and entry.get("_duration_seconds") is not None:
            usable.append(entry)
    speech_issues = [Issue(issue["code"], issue["message"], issue["recording_id"]) for issue in speech["issues"]]
    report = summarize(entries, usable, speech_issues + extra)
    report["experiment_id"] = "MD-003A2"
    report["speech_gate_usable_recordings"] = speech["usable_recordings"]
    report["existing_speech_checks_unchanged"] = True
    report["consent_version"] = CONSENT_VERSION
    report["permission_scope"] = list(PERMITTED_USE)
    report["training_started"] = False
    report["model_frozen"] = False
    from microduplex.consent_review import current_review_gate

    gate = current_review_gate()
    report["document_approved"] = gate["approved"]
    report["acquisition_blocked"] = gate["acquisition_blocked"]
    report["legal_review_completed"] = gate["legal_review_completed"]
    report["ready_for_recruitment"] = False
    report["ready_for_md003b"] = False if report["usable_recordings"] == 0 or gate["acquisition_blocked"] else report["ready_for_md003b"]
    return report


def _valid_timestamp(value: object) -> bool:
    if not isinstance(value, str) or TIMESTAMP_RE.fullmatch(value) is None:
        return False
    if value.lower() in PLACEHOLDER_IDS:
        return False
    try:
        datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return False
    return True
