"""MD-015 review package. It does not change the hold or approve consent."""

from __future__ import annotations

PACKAGE_VERSION = "md015-review-1"
STORED_CONSENT = "md003a2-draft-1"
PROPOSED_CONSENT = "md015-consent-draft-0"
VERDICT = "GOVERNANCE_PACKAGE_READY_FOR_REVIEW"

# Statuses copied from the MD-014 register. This module does not raise any of them.
LICENSING = (
    {
        "dataset_id": "switchboard-1-release-2",
        "md014_status": "LICENCE_REVIEW_REQUIRED",
        "md015_status": "LICENCE_REVIEW_REQUIRED",
        "approved_for_training": False,
        "letter_sent": False,
    },
    {
        "dataset_id": "fisher-english-part-1",
        "md014_status": "LICENCE_REVIEW_REQUIRED",
        "md015_status": "LICENCE_REVIEW_REQUIRED",
        "approved_for_training": False,
        "letter_sent": False,
    },
    {
        "dataset_id": "ami-meeting-corpus",
        "md014_status": "LICENCE_REVIEW_REQUIRED",
        "md015_status": "LICENCE_REVIEW_REQUIRED",
        "approved_for_training": False,
        "letter_sent": False,
    },
    {
        "dataset_id": "openslr-118-gramvaani",
        "md014_status": "RIGHTS_HOLDER_CLARIFICATION_REQUIRED",
        "md015_status": "RIGHTS_HOLDER_CLARIFICATION_REQUIRED",
        "approved_for_training": False,
        "letter_sent": False,
    },
    {
        "dataset_id": "indicvoices",
        "md014_status": "LICENCE_REVIEW_REQUIRED",
        "md015_status": "LICENCE_REVIEW_REQUIRED",
        "approved_for_training": False,
        "letter_sent": False,
    },
    {
        "dataset_id": "mucs-2021-hindi-english",
        "md014_status": "REJECTED",
        "md015_status": "REJECTED",
        "approved_for_training": False,
        "letter_sent": False,
    },
    {
        "dataset_id": "project-vaani",
        "md014_status": "REJECTED",
        "md015_status": "REJECTED",
        "approved_for_training": False,
        "letter_sent": False,
    },
)

GATES = (
    ("G1", "Revised consent approved"),
    ("G2", "Data-use rights verified"),
    ("G3", "Project hold formally lifted"),
    ("G4", "Data collection or download separately authorized"),
    ("G5", "Dataset provenance verified"),
    ("G6", "Conversational annotation verified"),
    ("G7", "Teacher supervision ready"),
    ("G8", "Candidate C training-readiness review passed"),
    ("G9", "Explicit written training authorization"),
)

APPROVAL_ROLES = (
    "organizational_project_owner",
    "data_controller",
    "qualified_legal_reviewer",
    "privacy_security_reviewer",
    "research_or_ethics_reviewer",
    "dataset_rights_holder",
    "technical_data_owner",
)


def approval_rows() -> list[dict]:
    return [
        {
            "role": role,
            "name": None,
            "approved": False,
            "evidence_reference": None,
            "timestamp": None,
        }
        for role in APPROVAL_ROLES
    ]


def gate_rows() -> list[dict]:
    return [
        {"id": gate_id, "name": name, "passed": False, "evidence_reference": None, "unlocks_next": False}
        for gate_id, name in GATES
    ]
