#!/usr/bin/env python3
"""Write the MD-003A5 hold status. Does not approve consent or open recruitment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.project_gate import project_status  # noqa: E402


def main() -> int:
    report = project_status()
    if any(report["operations"].values()) or report["training_allowed"] or report["recruitment_allowed"]:
        raise SystemExit("Refusing to write a status that opens recruitment or training.")
    if any(item["complete"] for item in report["blockers"]):
        raise SystemExit("Refusing to mark a blocker complete without evidence.")
    if report["status"] != "PROJECT_HOLD":
        print(json.dumps({
            "status": report["status"],
            "historical_report": "reports/md003a5_project_status.json",
            "historical_report_rewritten": False,
            "recruitment_allowed": report["recruitment_allowed"],
            "training_allowed": report["training_allowed"],
        }, indent=2))
        return 0
    audio_files = [
        path for path in (ROOT / "datasets").rglob("*")
        if path.is_file() and path.suffix.lower() in {".wav", ".flac", ".mp3"}
    ]
    manifest_rows = []
    manifest_dir = ROOT / "datasets" / "manifests"
    if manifest_dir.is_dir():
        for pattern in ("*.json", "*.jsonl"):
            manifest_rows.extend(manifest_dir.glob(pattern))
    report["verified_facts"] = {
        "consent_version": report["consent_version"],
        "draft_document_sha256": report["draft_document_sha256"],
        "draft_hash_matches_stated": report["draft_hash_matches_stated"],
        "dataset_file_count": len(audio_files),
        "corpus_manifest_rows": len(manifest_rows),
        "usable_recordings": 0 if not audio_files and not manifest_rows else None,
        "usable_minutes": 0.0 if not audio_files and not manifest_rows else None,
        "participant_count": 0,
        "training_started": False,
    }
    report["external_actions_not_occurred"] = [
        "data_controller_designated",
        "participant_contact_defined",
        "withdrawal_contact_defined",
        "retention_period_defined",
        "consent_submitted_for_review",
        "authorised_reviewer_identified",
        "approval_decision_received",
        "approval_evidence_recorded",
        "approved_document_hash_recorded",
        "participants_recruited",
        "recordings_accepted",
        "md003b_training_started",
    ]
    if report["verified_facts"]["usable_recordings"] != 0:
        raise SystemExit("Refusing to describe a non-empty corpus as empty.")
    destination = ROOT / "reports" / "md003a5_project_status.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "recruitment_allowed": report["recruitment_allowed"],
        "training_allowed": report["training_allowed"],
        "open_blockers": len(report["blockers"]),
        "usable_recordings": report["verified_facts"]["usable_recordings"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
