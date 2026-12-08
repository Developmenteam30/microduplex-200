"""Licence checks for external speech datasets.

This path does not create participant consent and does not authorize a download
by itself. An aggregate licence does not clear an upstream restriction.
"""

from __future__ import annotations

import json
from pathlib import Path


REQUIRED = ("dataset_id", "source_url", "version", "licence_name", "licence_evidence_url")
PLACEHOLDERS = frozenset({"", "unknown", "todo", "tbd", "see source", "n/a", "none", "placeholder"})
CONSENT_FIELDS = ("consent_record_id", "consent_status", "speaker_name")


def validate_candidate(row: dict) -> dict:
    issues: list[str] = []
    for key in CONSENT_FIELDS:
        if key in row:
            issues.append("participant_consent_fields_not_accepted")
            break
    for key in REQUIRED:
        value = row.get(key)
        if not isinstance(value, str) or value.strip().lower() in PLACEHOLDERS:
            issues.append(f"missing_{key}")
    if row.get("upstream_review_status") != "reviewed":
        issues.append("upstream_not_reviewed")
    if row.get("unresolved_upstream") is True:
        issues.append("unresolved_upstream")
    if row.get("aggregate_licence_overrides_upstream") is True:
        issues.append("aggregate_cannot_override_upstream")
    cleared = not issues and row.get("download_authorized") is True
    return {
        "dataset_id": row.get("dataset_id"),
        "issues": issues,
        "cleared_for_download": cleared,
    }


def load_catalogue(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_catalogue(catalogue: dict) -> dict:
    rows = catalogue.get("candidates")
    if not isinstance(rows, list):
        raise ValueError("Catalogue candidates must be a list")
    checked = [validate_candidate(row) for row in rows]
    return {
        "candidates_seen": len(rows),
        "cleared_for_download": sum(1 for row in checked if row["cleared_for_download"]),
        "results": checked,
    }
