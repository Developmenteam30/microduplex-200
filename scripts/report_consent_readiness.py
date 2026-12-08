#!/usr/bin/env python3
"""Write the MD-003A3 readiness report from the review file and the empty corpus."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.consent_review import current_review_gate  # noqa: E402
from microduplex.speech_dataset import load_directory  # noqa: E402


def main() -> int:
    gate = current_review_gate()
    manifest_dir = ROOT / "datasets" / "manifests"
    entries = []
    if manifest_dir.is_dir():
        for pattern in ("*.json", "*.jsonl"):
            for path in sorted(manifest_dir.glob(pattern)):
                entries.extend(load_directory(path, ROOT))
    audio_files = [
        path for path in (ROOT / "datasets").rglob("*")
        if path.is_file() and path.suffix.lower() in {".wav", ".flac", ".mp3"}
    ]
    report = {
        "experiment_id": "MD-003A3",
        "consent_version": gate["consent_version"],
        "legal_review_completed": gate["legal_review_completed"],
        "document_approved": gate["approved"],
        "approval_evidence_present": gate["approval_evidence_present"],
        "checklist_is_legal_approval": False,
        "acquisition_blocked": gate["acquisition_blocked"],
        "block_reasons": gate["block_reasons"],
        "permission_scope": gate["permission_scope"],
        "checklist": gate["checklist"],
        "withdrawal_workflow": {
            "implemented": True,
            "identifies_recordings_by_speaker_hash": True,
            "excludes_withdrawn_rows_from_usable_set": True,
            "quarantine_supported": True,
            "audit_stores_personal_data": False,
            "model_influence_reversed": False,
        },
        "recruitment_started": False,
        "participant_count": 0,
        "dataset_file_count": len(audio_files),
        "corpus_manifest_rows": len(entries),
        "usable_recordings": 0,
        "usable_minutes": 0.0,
        "speaker_count": 0,
        "language_minutes": {"hindi": 0.0, "english": 0.0, "hinglish": 0.0},
        "training_started": False,
        "model_frozen": False,
        "ready_for_recruitment": False,
        "ready_for_md003b": False,
        "blockers": [
            "Consent version md003a2-draft-1 has no authorised approval.",
            "No approval evidence file exists.",
            "The checklist is not legal approval.",
            "Contact, retention, storage, and third-party access are still open.",
            "No participants have been recruited and no recordings exist.",
            "MD-003B remains blocked.",
        ],
    }
    if entries or audio_files:
        report["usable_recordings"] = None
        raise SystemExit("Corpus is no longer empty; refuse to write a zero count.")
    destination = ROOT / "reports" / "md003a3_readiness.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "consent_version": report["consent_version"],
        "document_approved": report["document_approved"],
        "dataset_file_count": report["dataset_file_count"],
        "usable_recordings": report["usable_recordings"],
        "usable_minutes": report["usable_minutes"],
        "ready_for_md003b": report["ready_for_md003b"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
