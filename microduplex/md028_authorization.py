"""Synthetic-only training permission for MD-028.

This is not the real-data training gate. `training_gate.evaluate` stays on
DENY, and `request_training` still raises. The permission exists only because
the project owner asked for a synthetic feasibility run in this conversation.
"""

from __future__ import annotations

import json
from pathlib import Path

from microduplex.project_gate import project_status
from microduplex.training_gate import evaluate

OWNER_SYNTHETIC_AUTHORIZATION = {
    "authority": "Project owner",
    "decision": "AUTHORIZE_SYNTHETIC_TRAINING_EXPERIMENT",
    "decision_date": "2026-12-08",
    "milestone": "MD-028",
    "real_data_training_authorized": False,
    "scope": "synthetic_signals_only",
    "source": "Explicit project-owner instruction in the current project conversation",
}


class SyntheticExperimentDenied(RuntimeError):
    """The synthetic experiment record is missing or the real-data gate was opened."""


def _authorization_path(root: Path) -> Path:
    return Path(root) / "reports" / "md028_synthetic_authorization.json"


def stored_authorization(root: Path) -> dict | None:
    path = _authorization_path(root)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def synthetic_experiment_authorized(root: Path) -> bool:
    """True only when the stored record matches the owner instruction exactly."""
    return stored_authorization(root) == OWNER_SYNTHETIC_AUTHORIZATION


def governance(root: Path, *, synthetic_training_executed: bool) -> dict:
    status = project_status()
    gate = evaluate(root)
    report = {
        "PROJECT_ACTIVE": status["status"] == "PROJECT_ACTIVE",
        "PROJECT_HOLD": bool(status["project_hold"]),
        "SYNTHETIC_TRAINING_EXPERIMENT_AUTHORIZED": synthetic_experiment_authorized(root),
        "SYNTHETIC_TRAINING_EXECUTED": bool(synthetic_training_executed),
        "REAL_DATA_TRAINING_AUTHORIZED": False,
        "TRAINING_AUTHORIZED": bool(gate["training_authorized"]),
        "REAL_TRAINING_EXECUTED": False,
        "RECRUITMENT_ENABLED": bool(status["recruitment_allowed"]),
        "EXTERNAL_DATASET_DOWNLOADS_ENABLED": bool(status["external_dataset_downloads_enabled"]),
        "real_data_gate_decision": gate["decision"],
        "training_blocked": bool(status["training_blocked"]),
    }
    if report["TRAINING_AUTHORIZED"] or report["REAL_DATA_TRAINING_AUTHORIZED"] or report["REAL_TRAINING_EXECUTED"]:
        raise SyntheticExperimentDenied("real-data training flags must stay closed")
    if report["RECRUITMENT_ENABLED"] or report["EXTERNAL_DATASET_DOWNLOADS_ENABLED"]:
        raise SyntheticExperimentDenied("recruitment and downloads stay closed")
    return report


def assert_synthetic_experiment(root: Path) -> dict:
    report = governance(root, synthetic_training_executed=False)
    if not report["PROJECT_ACTIVE"] or report["PROJECT_HOLD"]:
        raise SyntheticExperimentDenied("the project is not active")
    if not report["SYNTHETIC_TRAINING_EXPERIMENT_AUTHORIZED"]:
        raise SyntheticExperimentDenied("synthetic experiment authorization is not recorded")
    if report["real_data_gate_decision"] != "DENY":
        raise SyntheticExperimentDenied("the real-data gate must stay on DENY")
    return report
