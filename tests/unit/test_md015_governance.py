"""MD-015 package checks. The hold and the stored consent stay unapproved."""

import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.md014_register import REGISTER  # noqa: E402
from microduplex.md015_package import LICENSING, VERDICT, approval_rows, gate_rows  # noqa: E402

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
TRACKED = (
    "switchboard-1-release-2",
    "fisher-english-part-1",
    "ami-meeting-corpus",
    "openslr-118-gramvaani",
    "indicvoices",
    "mucs-2021-hindi-english",
    "project-vaani",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Md015GovernanceTests(unittest.TestCase):
    def test_hold_and_frozen_assets_unchanged(self):
        hold = (ROOT / "docs" / "MD003A5_PROJECT_HOLD.md").read_text(encoding="utf-8")
        self.assertIn("PROJECT_HOLD", hold)
        self.assertIn("Participant recruitment | No", hold)
        consent = json.loads((ROOT / "datasets" / "collection" / "consent_review.json").read_text(encoding="utf-8"))
        self.assertEqual(consent["consent_version"], "md003a2-draft-1")
        self.assertFalse(consent["approved"])
        self.assertEqual(consent["permission_scope"], ["md003_codec_research"])
        self.assertEqual(_sha(ROOT / "microduplex" / "dialogue_d1.py"), "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa")
        self.assertEqual(_sha(ROOT / "microduplex" / "encodec_stream.py"), "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953")
        self.assertEqual(_sha(CHECKPOINT), "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf")
        text = (ROOT / "configs" / "candidate_c_training.yaml").read_text(encoding="utf-8")
        self.assertIn("f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220", text)

    def test_package_does_not_approve(self):
        self.assertEqual(VERDICT, "GOVERNANCE_PACKAGE_READY_FOR_REVIEW")
        self.assertTrue(all(row["passed"] is False and row["unlocks_next"] is False for row in gate_rows()))
        self.assertEqual(len(gate_rows()), 9)
        self.assertTrue(all(row["name"] is None and row["approved"] is False and row["timestamp"] is None for row in approval_rows()))
        by_id = {row["dataset_id"]: row for row in REGISTER}
        for item in LICENSING:
            self.assertIn(item["dataset_id"], TRACKED)
            self.assertEqual(item["md015_status"], by_id[item["dataset_id"]]["status"])
            self.assertFalse(item["approved_for_training"])
            self.assertFalse(item["letter_sent"])
        draft = (ROOT / "docs" / "MD015_REVISED_CONSENT_DRAFT.md").read_text(encoding="utf-8")
        self.assertIn("Not approved", draft)
        self.assertIn("[DECISION REQUIRED]", draft)
        self.assertNotIn("optimizer.step", (ROOT / "microduplex" / "md015_package.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
