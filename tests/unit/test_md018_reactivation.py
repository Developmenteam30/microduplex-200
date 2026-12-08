"""MD-018 checks. The hold, the consent file, and Candidate C stay as they were."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.candidate_c_config import configuration_hash  # noqa: E402
from microduplex.project_gate import project_status  # noqa: E402
from microduplex.training_gate import evaluate  # noqa: E402

STORED = "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220"


class Md018ReactivationTests(unittest.TestCase):
    def test_instruction_does_not_lift_the_hold_or_authorize_training(self):
        self.assertEqual(configuration_hash(), STORED)
        self.assertEqual(project_status()["status"], "PROJECT_ACTIVE")
        consent = json.loads((ROOT / "datasets" / "collection" / "consent_review.json").read_text(encoding="utf-8"))
        self.assertFalse(consent["approved"])
        self.assertFalse(consent["legal_review_completed"])
        report = evaluate(ROOT)
        self.assertEqual(report["decision"], "DENY")
        self.assertEqual([row["id"] for row in report["gates"] if row["passed"]], ["G3"])
        verdict = json.loads((ROOT / "reports" / "md018_final_verdict.json").read_text(encoding="utf-8"))
        self.assertEqual(verdict["verdict"], "LEGAL_APPROVAL_EVIDENCE_MISSING")
        self.assertFalse(verdict["training_authorized"])
        self.assertFalse(verdict["candidate_c_training_executed"])
        self.assertEqual(verdict["candidate_c_optimizer_steps"], 0)
        self.assertIsNone(verdict["selected_experiment"])
        audit = json.loads((ROOT / "reports" / "md018_dataset_audit.json").read_text(encoding="utf-8"))
        self.assertEqual(audit["fleurs"]["status"], "LICENCE_REVIEW_REQUIRED")
        self.assertEqual(audit["fleurs"]["usable_seconds"], 53640.953)
        self.assertEqual(audit["hinglish_conversational"]["hours"], 0)
        text = (ROOT / "scripts" / "md018_verify.py").read_text(encoding="utf-8")
        self.assertNotIn("optimizer.step", text)


if __name__ == "__main__":
    unittest.main()
