"""Consent-review gate for MD-003A3.

A checklist is not an approval. Collection stays blocked until an authorised
reviewer approves the exact consent version and an evidence file exists.
This module does not create that approval.
"""

from __future__ import annotations

import json
from pathlib import Path

from microduplex.acquisition import CONSENT_VERSION, PERMITTED_USE


REVIEW_PATH = Path(__file__).resolve().parents[1] / "datasets" / "collection" / "consent_review.json"


def load_review(path: Path | None = None) -> dict:
    source = path or REVIEW_PATH
    return json.loads(source.read_text(encoding="utf-8"))


def evaluate_review(review: dict, *, evidence_exists: bool = False) -> dict:
    reasons: list[str] = []
    if review.get("consent_version") != CONSENT_VERSION:
        reasons.append("consent_version_mismatch")
    if review.get("approved") is not True:
        reasons.append("not_approved")
    if review.get("legal_review_completed") is not True:
        reasons.append("legal_review_incomplete")
    reviewer = review.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        reasons.append("reviewer_missing")
    if review.get("checklist_is_legal_approval") is True:
        reasons.append("checklist_cannot_count_as_approval")
    if review.get("permission_scope") != PERMITTED_USE:
        reasons.append("permission_scope_mismatch")
    items = review.get("checklist")
    if not isinstance(items, list) or not items:
        reasons.append("checklist_missing")
    else:
        for item in items:
            if item.get("reviewer_accepted") is not True:
                reasons.append(f"checklist_open:{item.get('id')}")
    if not evidence_exists:
        reasons.append("approval_evidence_missing")
    return {
        "consent_version": review.get("consent_version"),
        "approved": False if reasons else True,
        "acquisition_blocked": bool(reasons),
        "block_reasons": reasons,
        "legal_review_completed": review.get("legal_review_completed") is True,
        "approval_evidence_present": evidence_exists,
        "checklist_is_legal_approval": False,
        "permission_scope": list(PERMITTED_USE),
        "reviewer_recorded": isinstance(reviewer, str) and bool(reviewer.strip()),
    }


def current_review_gate(path: Path | None = None) -> dict:
    review = load_review(path)
    evidence = review.get("approval_evidence")
    evidence_exists = isinstance(evidence, str) and bool(evidence) and Path(evidence).is_file()
    gate = evaluate_review(review, evidence_exists=evidence_exists)
    gate["checklist"] = review.get("checklist", [])
    return gate
