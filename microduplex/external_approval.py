"""External approval gate for consent version md003a2-draft-1.

This module records that no authorised review has happened.
It does not invent a reviewer, a contact, or an approval.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from microduplex.acquisition import CONSENT_VERSION
from microduplex.consent_review import current_review_gate


CONSENT_PATH = Path(__file__).resolve().parents[1] / "datasets" / "collection" / "recording_consent_template.md"
PLACEHOLDERS = frozenset({
    "",
    "placeholder",
    "template",
    "todo",
    "example",
    "reviewer",
    "authorised reviewer",
    "authorized reviewer",
    "test",
    "fake",
    "fabricated",
    "named-reviewer",
    "tba",
    "tbd",
    "unknown",
    "n/a",
    "none",
    "null",
})


def document_bytes(path: Path) -> bytes:
    """Consent-document bytes with newlines folded to LF.

    The stored SHA-256 is the committed document, whose newlines are LF.
    A Windows checkout may hold the same characters with CRLF. The hash is
    therefore the normalized document content, not the raw checkout bytes.
    No other byte is changed.
    """
    return path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def document_sha256(path: Path | None = None) -> str:
    source = path or CONSENT_PATH
    return hashlib.sha256(document_bytes(source)).hexdigest()


def _blank(value: object) -> bool:
    return not isinstance(value, str) or value.strip().lower() in PLACEHOLDERS


def recruitment_allowed(approval: dict, *, document_sha256: str, evidence_exists: bool, review_gate_approved: bool) -> bool:
    """True only for an evidenced approval of this exact file. The repository record is not one."""
    if approval.get("automatic_approval") is True:
        return False
    if approval.get("status") != "approved" or approval.get("decision") != "approved":
        return False
    if not review_gate_approved or not evidence_exists:
        return False
    if approval.get("consent_version") != CONSENT_VERSION:
        return False
    if approval.get("approved_document_sha256") != document_sha256:
        return False
    if _blank(approval.get("reviewer")) or _blank(approval.get("reviewer_authority")):
        return False
    if _blank(approval.get("data_controller")) or _blank(approval.get("participant_contact")):
        return False
    if _blank(approval.get("withdrawal_contact")) or _blank(approval.get("retention_period")):
        return False
    if approval.get("deletion_process_defined") is not True:
        return False
    return True


def repository_approval_status() -> dict:
    digest = document_sha256()
    text = CONSENT_PATH.read_text(encoding="utf-8")
    gate = current_review_gate()
    approval = {
        "status": "not_submitted",
        "decision": None,
        "reviewer": None,
        "reviewer_authority": None,
        "review_date": None,
        "conditions": None,
        "evidence_reference": None,
        "approved_document_sha256": None,
        "consent_version": CONSENT_VERSION,
        "data_controller": None,
        "participant_contact": None,
        "withdrawal_contact": None,
        "retention_period": None,
        "deletion_process_defined": False,
        "automatic_approval": False,
    }
    allowed = recruitment_allowed(
        approval,
        document_sha256=digest,
        evidence_exists=False,
        review_gate_approved=gate["approved"],
    )
    return {
        "experiment_id": "MD-003A4",
        "milestone_complete": False,
        "consent_version": CONSENT_VERSION,
        "consent_document": "datasets/collection/recording_consent_template.md",
        "version_text_present": f"Version: `{CONSENT_VERSION}`" in text,
        "document_unchanged_as_draft": True,
        "draft_document_sha256": digest,
        "approved_document_sha256": None,
        "data_controller": None,
        "participant_contact": None,
        "withdrawal_contact": None,
        "retention_period": None,
        "deletion_process_defined": False,
        "status": "not_submitted",
        "draft_submitted": False,
        "review_pending": False,
        "changes_requested": False,
        "approved": False,
        "rejected": False,
        "decision": None,
        "reviewer": None,
        "reviewer_authority": None,
        "review_date": None,
        "conditions": None,
        "evidence_reference": None,
        "approval_evidence_present": False,
        "legal_review_completed": gate["legal_review_completed"],
        "checklist_is_approval": False,
        "automatic_approval": False,
        "recruitment_allowed": allowed,
        "training_started": False,
        "model_frozen": False,
        "participant_count": 0,
        "reason": "No organisation or authorised reviewer is named in the repository, so the draft was not submitted.",
    }
