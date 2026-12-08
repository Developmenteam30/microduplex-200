"""MD-017 design checks. The yaml and the hold stay as they were."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.candidate_c_config import configuration_hash, load_config  # noqa: E402
from microduplex.training_gate import evaluate  # noqa: E402

STORED = "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220"


class Md017DesignTests(unittest.TestCase):
    def test_hash_matches_md013_and_gate_still_denies(self):
        loaded = load_config(ROOT / "configs" / "candidate_c_training.yaml")
        md013 = json.loads((ROOT / "reports" / "md013_final_verdict.json").read_text(encoding="utf-8"))
        self.assertEqual(configuration_hash(), STORED)
        self.assertEqual(loaded["configuration_sha256"], STORED)
        self.assertEqual(md013["configuration_sha256"], STORED)
        self.assertEqual(loaded["parameter_count"], 3_982_720)
        hold = (ROOT / "docs" / "MD003A5_PROJECT_HOLD.md").read_text(encoding="utf-8")
        self.assertIn("PROJECT_HOLD", hold)
        report = evaluate(ROOT)
        self.assertEqual(report["decision"], "DENY")
        self.assertEqual([row["id"] for row in report["gates"] if row["passed"]], ["G3"])
        verdict = json.loads((ROOT / "reports" / "md017_final_verdict.json").read_text(encoding="utf-8"))
        self.assertEqual(verdict["verdict"], "EXPERIMENT_DESIGN_READY_WITH_WARNINGS")
        self.assertFalse(verdict["training_authorized"])
        self.assertFalse(verdict["real_training_executed"])
        self.assertNotIn("optimizer.step", (ROOT / "scripts" / "md017_design.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
