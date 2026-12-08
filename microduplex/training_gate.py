"""Training authorization. Defaults to deny. Caller arguments cannot pass a gate."""

from __future__ import annotations

import json
from pathlib import Path

from microduplex.project_gate import OWNER_HOLD_REMOVAL

GATES = (
    ("G1", "Revised consent approved"),
    ("G2", "Data-use rights verified"),
    ("G3", "Project hold formally lifted"),
    ("G4", "Collection or download separately authorized"),
    ("G5", "Dataset provenance verified"),
    ("G6", "Conversational annotation verified"),
    ("G7", "Teacher supervision ready"),
    ("G8", "Candidate C readiness review passed"),
    ("G9", "Explicit written training authorization"),
)


def evaluate(root: Path) -> dict:
    """Read repository evidence. Environment variables and function arguments are not evidence."""
    root = Path(root)
    decision_path = root / "reports" / "md019_project_status.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8")) if decision_path.is_file() else {}
    hold_removed = all(decision.get(key) == value for key, value in OWNER_HOLD_REMOVAL.items())
    consent_path = root / "datasets" / "collection" / "consent_review.json"
    consent = json.loads(consent_path.read_text(encoding="utf-8")) if consent_path.is_file() else {}
    readiness_path = root / "reports" / "md013_final_verdict.json"
    readiness = json.loads(readiness_path.read_text(encoding="utf-8")) if readiness_path.is_file() else {}
    data_path = root / "reports" / "md014_final_verdict.json"
    data = json.loads(data_path.read_text(encoding="utf-8")) if data_path.is_file() else {}
    rows = {
        "G1": {
            "passed": False,
            "evidence": "datasets/collection/consent_review.json",
            "detail": f"stored consent {consent.get('consent_version')} approved={consent.get('approved')}",
        },
        "G2": {"passed": False, "evidence": "reports/md014_public_dataset_register.json", "detail": "no corpus accepted for training"},
        "G3": {
            "passed": hold_removed,
            "evidence": "reports/md019_project_status.json" if hold_removed else "docs/MD003A5_PROJECT_HOLD.md",
            "detail": "PROJECT_ACTIVE by project-owner decision REMOVE_PROJECT_HOLD" if hold_removed else "PROJECT_HOLD",
        },
        "G4": {"passed": False, "evidence": "docs/MD003A5_PROJECT_HOLD.md", "detail": "recruitment and dataset acceptance stay disabled"},
        "G5": {
            "passed": False,
            "evidence": "reports/md014_final_verdict.json",
            "detail": f"conversational_two_channel_seconds={data.get('conversational_two_channel_seconds')}",
        },
        "G6": {"passed": False, "evidence": "reports/md014_annotation_readiness.json", "detail": "annotated conversations are not an approved set"},
        "G7": {"passed": False, "evidence": "reports/md013_teacher_readiness.json", "detail": "no teacher checkpoint is approved"},
        "G8": {
            "passed": False,
            "evidence": "reports/md013_final_verdict.json",
            "detail": f"readiness verdict {readiness.get('verdict')}",
        },
        "G9": {"passed": False, "evidence": None, "detail": "no written training authorization is stored"},
    }
    return {
        "decision": "DENY",
        "training_authorized": False,
        "real_training_executed": False,
        "project_status": "PROJECT_ACTIVE" if hold_removed else "PROJECT_HOLD",
        "gates": [{"id": gate_id, "name": name, **rows[gate_id]} for gate_id, name in GATES],
        "bypass_accepted": False,
    }


class TrainingDenied(RuntimeError):
    """Real Candidate C training was requested and the gate denied it."""


def request_training(root: Path) -> dict:
    report = evaluate(root)
    if report["decision"] != "ALLOW":
        raise TrainingDenied("training authorization is NOT_GRANTED")
    return report
