#!/usr/bin/env python3
"""Write the MD-003A6 candidate report. Does not download audio."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.open_data import load_catalogue, validate_catalogue  # noqa: E402


def main() -> int:
    catalogue = load_catalogue(ROOT / "datasets" / "external" / "catalogue.json")
    validation = validate_catalogue(catalogue)
    if validation["cleared_for_download"] != 0:
        raise SystemExit("Refusing to mark an external dataset cleared in this audit.")
    report = {
        "experiment_id": "MD-003A6",
        "downloaded": False,
        "training_started": False,
        "project_hold_unchanged": True,
        "participant_consent_workflow_changed": False,
        "candidates_seen": validation["candidates_seen"],
        "cleared_for_download": validation["cleared_for_download"],
        "validation": validation["results"],
        "candidates": catalogue["candidates"],
        "ranked_ids": [row["dataset_id"] for row in sorted(catalogue["candidates"], key=lambda row: row["rank"])],
        "download_pilot": {
            "authorized": False,
            "minutes_downloaded": 0,
            "proposed_primary_id": "common-voice-scripted-27-hindi",
            "english_status": "deferred",
            "hinglish_status": "no_verified_candidate",
            "language_balance_met": False,
            "split_rule": "After any later download, put each speaker hash in only one of train, validation, or test. Do not treat the published Common Voice split as speaker-independent until that check exists.",
            "reason": "No candidate is cleared. Hindi Common Voice 27 is the strongest verified file, the English archive is 88.43 GB with no verified subset, and no Hinglish source cleared upstream review.",
        },
    }
    destination = ROOT / "reports" / "md003a6_dataset_candidates.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "candidates_seen": report["candidates_seen"],
        "cleared_for_download": report["cleared_for_download"],
        "download_pilot_authorized": report["download_pilot"]["authorized"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
