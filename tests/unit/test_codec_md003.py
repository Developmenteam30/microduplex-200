import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.codec.gates import evaluate_gates  # noqa: E402
from microduplex.codec.size import variant_table  # noqa: E402


class CodecPlanTests(unittest.TestCase):
    def test_three_sizes_stay_under_the_package_limit(self):
        rows = variant_table()
        self.assertEqual([row["id"] for row in rows], ["c1", "c2", "c3"])
        for row in rows:
            self.assertLessEqual(row["encoder_params"], row["encoder_cap"])
            self.assertLessEqual(row["decoder_params"], row["decoder_cap"])
            self.assertLess(row["complete_model_int8_bytes"], 200_000_000)
            self.assertGreater(row["encoder_params"], row["encoder_cap"] - 1_000_000)

    def test_loss_decrease_does_not_pass(self):
        report = {
            "sample_rate": 24000,
            "frame_rate": 12.5,
            "encoder_causal": True,
            "decoder_streaming": True,
            "encoder_params": 100,
            "decoder_params": 100,
            "encoder_cap": 15_000_000,
            "decoder_cap": 15_000_000,
            "languages_evaluated": ["hindi", "english", "hinglish"],
            "human_listening_passed": False,
            "content_preserved": True,
            "exported_checkpoint_bytes": 10,
            "network_used_at_inference": False,
            "training_loss_decreased": True,
        }
        decision = evaluate_gates(report)
        self.assertFalse(decision["passed"])
        self.assertIn("human_listening", decision["failed_gates"])
        self.assertTrue(decision["rejected_because_loss_only"])


if __name__ == "__main__":
    unittest.main()
