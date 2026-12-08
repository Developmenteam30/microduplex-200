"""MD-011 structural checks. Untrained weights are not treated as speech."""

import hashlib
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, DialogueD1  # noqa: E402
from microduplex.md007_kernels import initial_cache, step_variant  # noqa: E402
from microduplex.md011_experimental import (  # noqa: E402
    CANDIDATE_B,
    CANDIDATE_C,
    D1,
    ENCODEC_BYTES,
    PACKAGE_LIMIT,
    ExperimentalDialogue,
    d1_macs_match,
    kv_bytes,
    macs,
    package_bytes,
    weight_bytes,
)
from microduplex.md011_tail import investigate  # noqa: E402

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
EXPECTED_CHECKPOINT = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"
EXPECTED_ADAPTER = "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953"
EXPECTED_DIALOGUE = "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Md011ArchitectureTests(unittest.TestCase):
    def test_frozen_assets_and_d1_count(self):
        self.assertEqual(_sha(ROOT / "microduplex" / "dialogue_d1.py"), EXPECTED_DIALOGUE)
        self.assertEqual(_sha(ROOT / "microduplex" / "encodec_stream.py"), EXPECTED_ADAPTER)
        self.assertEqual(_sha(CHECKPOINT), EXPECTED_CHECKPOINT)
        model = DialogueD1()
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), EXPECTED_PARAMETERS)
        experimental = ExperimentalDialogue(D1)
        self.assertEqual(experimental.parameter_count(), EXPECTED_PARAMETERS)

    def test_candidate_shapes_keep_eight_books_and_shrink(self):
        self.assertTrue(d1_macs_match(600))
        self.assertTrue(d1_macs_match(1200))
        base = ExperimentalDialogue(D1).parameter_count()
        reduced = ExperimentalDialogue(CANDIDATE_B)
        compact = ExperimentalDialogue(CANDIDATE_C)
        self.assertLess(reduced.parameter_count(), base)
        self.assertLess(compact.parameter_count(), reduced.parameter_count())
        self.assertEqual(macs(CANDIDATE_C, 1200)["codebooks"], 8)
        self.assertLess(macs(CANDIDATE_C, 1200)["frame"], macs(D1, 1200)["frame"])
        self.assertLess(kv_bytes(CANDIDATE_C, 1200)["total"], kv_bytes(D1, 1200)["total"])
        for shape in (D1, CANDIDATE_B, CANDIDATE_C):
            self.assertFalse(shape.parallel_codebooks)

    def test_package_math_does_not_round_down(self):
        dialogue = EXPECTED_PARAMETERS * 4
        report = package_bytes(dialogue)
        self.assertEqual(report["codec_bytes"], ENCODEC_BYTES)
        self.assertEqual(report["total_bytes"], ENCODEC_BYTES + dialogue)
        self.assertEqual(report["remaining_bytes"], PACKAGE_LIMIT - report["total_bytes"])
        self.assertLess(report["total_bytes"], PACKAGE_LIMIT)
        over = package_bytes(PACKAGE_LIMIT)
        self.assertFalse(over["within_limit"])
        self.assertLess(over["remaining_bytes"], 0)

    def test_cache_caps_and_eight_codes_are_deterministic(self):
        model = ExperimentalDialogue(CANDIDATE_C)
        model.reset_deterministic()
        model.eval()
        other = ExperimentalDialogue(CANDIDATE_C)
        other.reset_deterministic()
        other.eval()
        left = initial_cache(model, "stack", 4)
        right = initial_cache(other, "stack", 4)
        prev_l = torch.zeros(1, 8, dtype=torch.long)
        prev_r = prev_l.clone()
        lang = torch.tensor([1])
        user = torch.arange(8).view(1, 8)
        for index in range(6):
            result, left, _ = step_variant(model, (user + index) % 1024, prev_l, lang, left, index, "stack")
            twin, right, _ = step_variant(other, (user + index) % 1024, prev_r, lang, right, index, "stack")
            self.assertEqual(tuple(result.codes.shape), (1, 8))
            self.assertTrue(torch.equal(result.codes, twin.codes))
            self.assertEqual(tuple(result.user_activity.shape), (1, 2))
            self.assertEqual(tuple(result.turn_mode.shape), (1, 4))
            prev_l = result.codes
            prev_r = twin.codes
            self.assertEqual(left[0].frames(), min(index + 1, 4))
        self.assertGreater(weight_bytes(model), 0)

    def test_streaming_remainder_stays_pending(self):
        report = investigate((2560, 2561))
        by_length = {row["samples"]: row for row in report["rows"]}
        self.assertEqual(by_length[2560]["pending"], 0)
        self.assertEqual(by_length[2561]["pending"], 1)
        self.assertFalse(report["zero_pad_probe"]["equivalent"])
        self.assertFalse(report["adapter_modified"])

    def test_sources_do_not_train(self):
        for name in ("md011_experimental.py", "md011_tail.py"):
            text = (ROOT / "microduplex" / name).read_text()
            self.assertNotIn("optimizer.step", text)
            self.assertNotIn("torch.optim", text)


if __name__ == "__main__":
    unittest.main()
