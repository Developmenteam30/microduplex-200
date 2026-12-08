import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class CommonVoiceHindiReviewTests(unittest.TestCase):
    def test_decision_stays_unresolved_and_the_download_stays_closed(self):
        review = json.loads((ROOT / "reports" / "md003a7_common_voice_hindi.json").read_text(encoding="utf-8"))
        catalogue = json.loads((ROOT / "datasets" / "external" / "catalogue.json").read_text(encoding="utf-8"))
        hindi = next(row for row in catalogue["candidates"] if row["dataset_id"] == "common-voice-scripted-27-hindi")
        self.assertEqual(review["decision"], "LEGAL_CLARIFICATION_REQUIRED")
        self.assertFalse(review["download_authorized"])
        self.assertFalse(review["accepted_into_corpus"])
        self.assertFalse(review["training_started"])
        self.assertFalse(review["decision_is_legal_advice"])
        self.assertFalse(hindi["download_authorized"])
        self.assertIn("retain_hashed_client_id_for_splits", review["permissions"])
        self.assertEqual(review["permissions"]["retain_hashed_client_id_for_splits"], "unresolved")
        self.assertTrue(review["unresolved_questions"])


if __name__ == "__main__":
    unittest.main()
