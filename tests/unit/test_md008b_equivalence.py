"""MD-008B invariants. Cross-CPU timing lives in the measurement script."""

import hashlib
import inspect
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, GroupedAttention  # noqa: E402
from microduplex.live_pipeline import HOP, DialogueRuntime, MacSpeechPipeline, load_frozen_codec  # noqa: E402
from scripts.md008b_native_arm64 import (  # noqa: E402
    EXPECTED_ADAPTER,
    EXPECTED_CHECKPOINT,
    EXPECTED_DIALOGUE,
    TAIL_LENGTHS,
    equivalence_bundle,
    frozen_hashes,
    identity,
    tail_cases,
)


def _tone(n: int):
    import numpy as np

    times = np.arange(n, dtype=np.float64) / 24000.0
    return (0.05 * np.sin(2.0 * np.pi * 180.0 * times)).astype(np.float32)


class Md008BEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec = load_frozen_codec()

    def test_identity_reports_translation_and_frozen_hashes(self):
        info = identity()
        self.assertIn(info["python_machine"], {"arm64", "aarch64", "x86_64"})
        self.assertIn(info["process_translated"], {0, 1, None})
        hashes = frozen_hashes()
        self.assertTrue(hashes["hashes_match_frozen"])
        self.assertEqual(hashes["checkpoint"], EXPECTED_CHECKPOINT)
        self.assertEqual(hashes["microduplex/encodec_stream.py"], EXPECTED_ADAPTER)
        self.assertEqual(hashes["microduplex/dialogue_d1.py"], EXPECTED_DIALOGUE)
        self.assertIn("repeat_interleave", inspect.getsource(GroupedAttention.forward))
        self.assertNotIn("torch.save", Path(ROOT / "scripts" / "md008b_native_arm64.py").read_text())

    def test_stack_is_deterministic_with_eight_codebooks(self):
        bundle = equivalence_bundle(self.codec)
        self.assertEqual(bundle["parameter_count"], EXPECTED_PARAMETERS)
        self.assertTrue(bundle["within_env_deterministic"])
        self.assertEqual(bundle["dialogue_mode"], "stack")
        self.assertGreaterEqual(len(bundle["dialogue_steps"]), 4)
        for step in bundle["dialogue_steps"]:
            self.assertEqual(step["codebook_count"], 8)
            self.assertEqual(step["codes_shape"], [1, 8])
            self.assertTrue(all(0 <= code < 1024 for code in step["codes"]))
        self.assertGreater(bundle["encodec_frames"], 0)
        self.assertEqual(bundle["encodec_shape_per_frame"], [1, 8])

    def test_partial_lengths_stay_pending_until_a_whole_hop(self):
        report = tail_cases(self.codec)[0]
        by_length = {row["samples"]: row for row in report["from_cold_start"]}
        self.assertEqual(set(by_length), set(TAIL_LENGTHS))
        for row in report["from_cold_start"]:
            self.assertTrue(row["matches_accounting"], row)
            self.assertFalse(row["discarded"], row)
            self.assertEqual(row["pending_samples"], row["expected_pending"])
        self.assertEqual(by_length[319]["frames"], 0)
        self.assertEqual(by_length[319]["pending_samples"], 319)
        self.assertEqual(by_length[320]["frames"], 0)
        self.assertEqual(by_length[320]["pending_samples"], 320)
        self.assertEqual(by_length[2240]["frames"], 7)
        self.assertEqual(by_length[2240]["pending_samples"], 0)
        self.assertEqual(by_length[2241]["frames"], 7)
        self.assertEqual(by_length[2241]["pending_samples"], 1)
        after = {row["samples"]: row for row in report["after_prime"]}
        self.assertEqual(after[319]["emitted_frames"], 0)
        self.assertEqual(after[319]["pending_samples"], 319)
        self.assertEqual(after[320]["emitted_frames"], 1)
        self.assertEqual(after[320]["pending_samples"], 0)
        self.assertEqual(after[321]["emitted_frames"], 1)
        self.assertEqual(after[321]["pending_samples"], 1)
        for row in report["after_prime"]:
            self.assertTrue(row["kept_short_of_hop"], row)

    def test_two_runs_keep_the_same_codes(self):
        left = equivalence_bundle(self.codec)
        right = equivalence_bundle(self.codec)
        self.assertEqual(left["encodec_codes"], right["encodec_codes"])
        self.assertEqual(
            [step["codes"] for step in left["dialogue_steps"]],
            [step["codes"] for step in right["dialogue_steps"]],
        )
        digest = hashlib.sha256(repr(left["dialogue_steps"][0]["codes"]).encode()).hexdigest()
        self.assertEqual(len(digest), 64)

    def test_pipeline_parameter_guard(self):
        pipeline = MacSpeechPipeline(codec=self.codec, dialogue=DialogueRuntime())
        count = sum(parameter.numel() for parameter in pipeline.dialogue.model.parameters())
        self.assertEqual(count, EXPECTED_PARAMETERS)
        self.assertEqual(HOP, 320)


if __name__ == "__main__":
    unittest.main()
