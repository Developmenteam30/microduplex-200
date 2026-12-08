"""Write the MD-019 status reports. Does not train Candidate C."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.candidate_c_config import configuration_hash, load_config  # noqa: E402
from microduplex.md011_experimental import CANDIDATE_C, ExperimentalDialogue, package_bytes, weight_bytes  # noqa: E402
from microduplex.project_gate import OWNER_HOLD_REMOVAL, project_status  # noqa: E402
from microduplex.training_gate import evaluate  # noqa: E402

EXPECTED = {
    "dialogue_d1.py": "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa",
    "encodec_stream.py": "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953",
    "encodec": "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf",
    "configuration": "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220",
}
CHECKPOINT = Path.home() / ".cache/torch/hub/checkpoints/encodec_24khz-d7cc33bc.th"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    status = project_status()
    gate = evaluate(ROOT)
    loaded = load_config(ROOT / "configs" / "candidate_c_training.yaml")
    config_hash = configuration_hash()
    frozen = {
        "microduplex/dialogue_d1.py": _sha(ROOT / "microduplex" / "dialogue_d1.py"),
        "microduplex/encodec_stream.py": _sha(ROOT / "microduplex" / "encodec_stream.py"),
        "encodec_checkpoint": _sha(CHECKPOINT),
    }
    if (
        frozen["microduplex/dialogue_d1.py"] != EXPECTED["dialogue_d1.py"]
        or frozen["microduplex/encodec_stream.py"] != EXPECTED["encodec_stream.py"]
        or frozen["encodec_checkpoint"] != EXPECTED["encodec"]
        or config_hash != EXPECTED["configuration"]
        or loaded["configuration_sha256"] != EXPECTED["configuration"]
        or status["status"] != "PROJECT_ACTIVE"
        or gate["decision"] != "DENY"
    ):
        raise SystemExit("status or frozen asset check failed")
    model = ExperimentalDialogue(CANDIDATE_C)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    packaged = package_bytes(weight_bytes(model))
    if parameters != 3_982_720 or packaged["total_bytes"] != 109_102_409:
        raise SystemExit("Candidate C shape changed")
    reports = ROOT / "reports"
    decision = {
        "stamp_utc": stamp,
        **OWNER_HOLD_REMOVAL,
        "project_status": "PROJECT_ACTIVE",
        "project_hold": False,
        "training_blocked": True,
        "training_authorized": False,
        "real_training_executed": False,
        "candidate_c_optimizer_steps": 0,
        "recruitment_enabled": False,
        "external_dataset_downloads_enabled": False,
        "synthetic_testing_enabled": True,
        "engineering_work_enabled": True,
        "legal_approval_verified": False,
        "owner_legal_name": None,
        "evidence": ["docs/MD019_PROJECT_REACTIVATION_DECISION.md"],
        "unknowns": ["Legal approval document is not in the repository.", "No data controller is named."],
    }
    (reports / "md019_project_status.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    (reports / "md019_hold_removal.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "removed": True,
                "previous_status": "PROJECT_HOLD",
                "project_status": status["status"],
                "project_hold": status["project_hold"],
                "operations": status["operations"],
                "blockers_open": [item["id"] for item in status["blockers"] if not item["complete"]],
                "evidence": ["microduplex/project_gate.py", "reports/md019_project_status.json"],
                "unknowns": ["Recruitment evidence is still absent."],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md019_authorization_status.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "project_status": gate["project_status"],
                "training_authorized": gate["training_authorized"],
                "real_training_executed": gate["real_training_executed"],
                "decision": gate["decision"],
                "legal_approval_verified": False,
                "gates": gate["gates"],
                "bypass_accepted": gate["bypass_accepted"],
                "evidence": ["microduplex/training_gate.py"],
                "unknowns": ["G1, G2, and G4 through G9 have no new evidence."],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md019_asset_integrity.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "hashes": frozen,
                "configuration_sha256": config_hash,
                "parameters": parameters,
                "package_bytes": packaged["total_bytes"],
                "package_budget_remaining_bytes": packaged["remaining_bytes"],
                "weights_modified": False,
                "candidate_c_optimizer_steps": 0,
                "evidence": ["configs/candidate_c_training.yaml"],
                "unknowns": [],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md019_final_verdict.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "verdict": "PROJECT_REACTIVATED_HOLD_REMOVED",
                "project_status": "PROJECT_ACTIVE",
                "project_hold": False,
                "training_blocked": True,
                "training_authorized": False,
                "real_training_executed": False,
                "candidate_c_optimizer_steps": 0,
                "recruitment_enabled": False,
                "external_dataset_downloads_enabled": False,
                "synthetic_testing_enabled": True,
                "engineering_work_enabled": True,
                "legal_approval_verified": False,
                "outstanding_gates": [row["id"] for row in gate["gates"] if not row["passed"]],
                "evidence": ["reports/md019_project_status.json", "microduplex/training_gate.py"],
                "unknowns": ["The legal approval file is still absent."],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("PROJECT_REACTIVATED_HOLD_REMOVED", parameters, packaged["total_bytes"])


if __name__ == "__main__":
    main()
