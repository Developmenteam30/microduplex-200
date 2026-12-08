import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.open_data import validate_candidate, validate_catalogue  # noqa: E402


def _row(**overrides) -> dict:
    payload = {
        "dataset_id": "example-set",
        "source_url": "https://example.invalid/set",
        "version": "1",
        "licence_name": "CC0-1.0",
        "licence_evidence_url": "https://example.invalid/licence",
        "upstream_review_status": "reviewed",
        "unresolved_upstream": False,
        "aggregate_licence_overrides_upstream": False,
        "download_authorized": True,
    }
    payload.update(overrides)
    return payload


class OpenDataTests(unittest.TestCase):
    def test_shipped_catalogue_clears_nothing(self):
        catalogue = json.loads((ROOT / "datasets" / "external" / "catalogue.json").read_text(encoding="utf-8"))
        report = validate_catalogue(catalogue)
        self.assertGreater(report["candidates_seen"], 0)
        self.assertEqual(report["cleared_for_download"], 0)
        self.assertTrue(all(row["download_authorized"] is False for row in catalogue["candidates"]))
        hinglish = next(row for row in catalogue["candidates"] if row["dataset_id"] == "agarwalayushi-hinglish")
        self.assertIn("unresolved_upstream", validate_candidate(hinglish)["issues"])

    def test_missing_licence_upstream_conflict_and_consent_fields_are_rejected(self):
        self.assertIn("missing_licence_name", validate_candidate(_row(licence_name=""))["issues"])
        self.assertIn("missing_licence_name", validate_candidate(_row(licence_name="see source"))["issues"])
        self.assertIn("unresolved_upstream", validate_candidate(_row(unresolved_upstream=True))["issues"])
        self.assertIn(
            "aggregate_cannot_override_upstream",
            validate_candidate(_row(aggregate_licence_overrides_upstream=True))["issues"],
        )
        self.assertIn(
            "participant_consent_fields_not_accepted",
            validate_candidate(_row(consent_record_id="consent-made-up"))["issues"],
        )
        self.assertFalse(validate_candidate(_row(upstream_review_status="pending"))["cleared_for_download"])

    def test_evidence_without_authorization_is_not_acceptance(self):
        result = validate_candidate(_row(download_authorized=False))
        self.assertEqual(result["issues"], [])
        self.assertFalse(result["cleared_for_download"])


if __name__ == "__main__":
    unittest.main()
