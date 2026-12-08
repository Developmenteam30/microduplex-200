"""Authoritative project status.

MD-019 removes the blanket project hold. Recruitment, dataset acceptance,
downloads, and training stay closed until their own evidence exists.
This module does not create approval, contacts, or participant records.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from microduplex.acquisition import CONSENT_VERSION
from microduplex.external_approval import PLACEHOLDERS, document_sha256, repository_approval_status


ROOT = Path(__file__).resolve().parents[1]
PRIOR_STATUS_PATH = ROOT / "reports" / "md003a4_approval_status.json"
STATED_DRAFT_SHA256 = "9cfaed1f03f1ceeccdbd96cb3fa7fc015753eda66b06813b38f3be779f94e581"
STATUSES = (
    "PROJECT_HOLD",
    "PROJECT_ACTIVE",
    "CONSENT_DRAFT",
    "SUBMITTED_FOR_REVIEW",
    "CHANGES_REQUESTED",
    "APPROVED",
    "REJECTED",
)
# The project owner's MD-019 instruction. It is not a legal approval and it does not name a person.
OWNER_HOLD_REMOVAL = {
    "decision": "REMOVE_PROJECT_HOLD",
    "previous_status": "PROJECT_HOLD",
    "new_status": "PROJECT_ACTIVE",
    "authority": "Project owner",
    "source": "Explicit project-owner instruction in the current project conversation",
    "decision_date": "2026-12-07",
    "reason": "Authorize continued project development and preparation instead of maintaining a blanket project hold.",
}
OPERATIONS = ("recruitment", "recording_ingestion", "dataset_acceptance", "md003b_training")
TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
EVIDENCE_FIELDS = (
    "data_controller",
    "participant_contact",
    "withdrawal_contact",
    "retention_period",
    "deletion_terms",
    "submission_reference",
    "reviewer",
    "reviewer_authority",
    "evidence_reference",
)


def _blank(value: object) -> bool:
    return not isinstance(value, str) or value.strip().lower() in PLACEHOLDERS


def evidence_gaps(evidence: dict | None, document_sha256: str) -> list[str]:
    if not evidence:
        return ["evidence_missing"]
    gaps: list[str] = []
    if evidence.get("manual_status") is True or evidence.get("checklist_only") is True or evidence.get("hash_only") is True:
        gaps.append("status_without_evidence")
    if evidence.get("automatic") is True:
        gaps.append("automatic_approval")
    for key in EVIDENCE_FIELDS:
        if _blank(evidence.get(key)):
            gaps.append(f"missing:{key}")
    if evidence.get("submitted") is not True:
        gaps.append("unsubmitted")
    if evidence.get("evidence_exists") is not True:
        gaps.append("approval_evidence_missing")
    if evidence.get("decision") != "approved":
        gaps.append("approval_decision_missing")
    if evidence.get("conditions_satisfied") is not True:
        gaps.append("conditions_unsatisfied")
    if evidence.get("approved_version") != CONSENT_VERSION:
        gaps.append("version_mismatch")
    approved_sha = evidence.get("approved_sha256")
    claimed_sha = evidence.get("document_sha256")
    if approved_sha != document_sha256 or claimed_sha != document_sha256 or approved_sha != claimed_sha:
        gaps.append("document_hash_mismatch")
    return gaps


def corpus_gaps(corpus: dict | None) -> list[str]:
    corpus = corpus or {}
    gaps = []
    if not isinstance(corpus.get("usable_recordings"), int) or corpus.get("usable_recordings", 0) <= 0:
        gaps.append("no_real_recordings")
    if corpus.get("consent_valid") is not True:
        gaps.append("consent_records_invalid")
    if corpus.get("speech_validation_passed") is not True:
        gaps.append("speech_validation_failed")
    if corpus.get("splits_valid") is not True:
        gaps.append("splits_invalid")
    if corpus.get("speaker_leakage_passing") is not True:
        gaps.append("speaker_leakage")
    return gaps


def evaluate_transition(current: str, target: str, evidence: dict | None, document_sha256: str, corpus: dict | None = None) -> dict:
    """Decide a future transition. This does not change the repository status."""
    if current not in STATUSES or target not in STATUSES:
        return {"accepted": False, "reason": "invalid_state", "recruitment_allowed": False, "training_allowed": False, "gaps": ["invalid_state"]}
    if target != "APPROVED":
        return {"accepted": False, "reason": "invalid_state", "recruitment_allowed": False, "training_allowed": False, "gaps": ["approval_required"]}
    gaps = evidence_gaps(evidence, document_sha256)
    if gaps:
        return {"accepted": False, "reason": "requirements_unsatisfied", "recruitment_allowed": False, "training_allowed": False, "gaps": gaps}
    training_gaps = corpus_gaps(corpus)
    return {
        "accepted": True,
        "reason": "evidence_satisfied",
        "status": "APPROVED",
        "recruitment_allowed": True,
        "recording_ingestion_allowed": True,
        "dataset_acceptance_allowed": True,
        "training_allowed": not training_gaps,
        "training_gaps": training_gaps,
        "gaps": [],
    }


def blocker_register(approval: dict, digest: str) -> list[dict]:
    checks = {
        "data_controller": approval.get("data_controller") is not None,
        "participant_contact": approval.get("participant_contact") is not None,
        "withdrawal_contact": approval.get("withdrawal_contact") is not None,
        "retention_and_deletion_policy": approval.get("retention_period") is not None and approval.get("deletion_process_defined") is True,
        "consent_review_submission": approval.get("draft_submitted") is True,
        "authorised_reviewer": approval.get("reviewer") is not None and approval.get("reviewer_authority") is not None,
        "approval_decision": approval.get("decision") in {"approved", "rejected", "changes_requested"},
        "approval_evidence": approval.get("approval_evidence_present") is True and approval.get("evidence_reference") is not None,
        "approved_document_version_and_sha256": approval.get("approved_document_sha256") == digest and digest == STATED_DRAFT_SHA256,
    }
    return [
        {
            "id": key,
            "status": "open" if not value else "satisfied",
            "complete": value,
            "evidence_reference": None,
        }
        for key, value in checks.items()
    ]


def _prior_recorded_status() -> str | None:
    if not PRIOR_STATUS_PATH.is_file():
        return None
    payload = json.loads(PRIOR_STATUS_PATH.read_text(encoding="utf-8"))
    if payload.get("status") == "not_submitted" and payload.get("approved") is False and payload.get("reviewer") is None:
        return "not_submitted"
    return None


def hold_removed(payload: dict | None = None) -> bool:
    """True only when the stored MD-019 decision matches the owner instruction."""
    if payload is None:
        path = ROOT / "reports" / "md019_project_status.json"
        if not path.is_file():
            return False
        payload = json.loads(path.read_text(encoding="utf-8"))
    return all(payload.get(key) == value for key, value in OWNER_HOLD_REMOVAL.items())


def project_status() -> dict:
    approval = repository_approval_status()
    digest = document_sha256()
    prior = _prior_recorded_status()
    claimed = approval.get("status")
    # A stored word such as "approved" cannot open recruitment or training.
    blockers = blocker_register(approval, digest)
    evidence_complete = not any(not item["complete"] for item in blockers)
    legally_approved = (
        evidence_complete
        and claimed == "approved"
        and approval.get("recruitment_allowed") is True
        and approval.get("approved_document_sha256") == digest
    )
    removed = hold_removed()
    derived = "PROJECT_ACTIVE" if removed else "PROJECT_HOLD"
    operations = {name: False for name in OPERATIONS}
    if legally_approved:
        operations["recruitment"] = True
        operations["recording_ingestion"] = True
        operations["dataset_acceptance"] = True
    event = {
        "event_type": "project_hold_removed" if removed else "project_hold_recorded",
        "timestamp_utc": "2026-12-07T08:38:00Z" if removed else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "document_version": CONSENT_VERSION,
        "document_sha256": digest,
        "evidence_reference": "docs/MD019_PROJECT_REACTIVATION_DECISION.md" if removed else None,
        "status_before": "PROJECT_HOLD" if removed else prior,
        "status_after": derived,
    }
    return {
        "experiment_id": "MD-019" if removed else "MD-003A5",
        "status": derived,
        "project_hold": not removed,
        "engineering_work_enabled": removed,
        "synthetic_testing_enabled": removed,
        "external_dataset_downloads_enabled": False,
        "training_blocked": True,
        "status_derived_from_evidence": True,
        "manual_status_ignored": claimed,
        "consent_version": CONSENT_VERSION,
        "draft_document_sha256": digest,
        "stated_draft_sha256": STATED_DRAFT_SHA256,
        "draft_hash_matches_stated": digest == STATED_DRAFT_SHA256,
        "approved_document_sha256": approval.get("approved_document_sha256"),
        "operations": operations,
        "blockers": blockers,
        "evidence_log": [event],
        "recruitment_allowed": operations["recruitment"],
        "recording_ingestion_allowed": operations["recording_ingestion"],
        "dataset_acceptance_allowed": operations["dataset_acceptance"],
        "training_allowed": operations["md003b_training"],
        "training_started": False,
        "participant_count": approval.get("participant_count", 0),
    }


def operation_allowed(operation: str) -> bool:
    if operation not in OPERATIONS:
        return False
    return project_status()["operations"][operation] is True


def development_allowed() -> bool:
    """Project engineering is allowed once the blanket hold is removed."""
    status = project_status()
    return status["status"] == "PROJECT_ACTIVE" and status["engineering_work_enabled"] is True


def synthetic_testing_enabled() -> bool:
    return project_status()["synthetic_testing_enabled"] is True


def external_downloads_enabled() -> bool:
    """Downloads stay off. Environment variables are not read."""
    return False


def real_dataset_processing_allowed() -> bool:
    """Unapproved audio cannot enter training. Environment variables are not read."""
    return project_status()["operations"]["dataset_acceptance"] is True and project_status()["training_allowed"] is True
