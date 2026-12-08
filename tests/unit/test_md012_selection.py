"""MD-012 selection checks. No training and no frozen-file edits."""

import hashlib
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, DialogueD1  # noqa: E402
from microduplex.md007_kernels import initial_cache, step_variant  # noqa: E402
from microduplex.md011_experimental import CANDIDATE_C, ENCODEC_BYTES, ExperimentalDialogue  # noqa: E402
from microduplex.md012_review import package_table, structural_duplex  # noqa: E402

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Md012SelectionTests(unittest.TestCase):
    def test_frozen_hashes_and_package_bytes(self):
        self.assertEqual(_sha(ROOT / "microduplex" / "dialogue_d1.py"), "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa")
        self.assertEqual(_sha(ROOT / "microduplex" / "encodec_stream.py"), "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953")
        self.assertEqual(_sha(CHECKPOINT), "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf")
        self.assertEqual(CHECKPOINT.stat().st_size, ENCODEC_BYTES)
        self.assertEqual(sum(parameter.numel() for parameter in DialogueD1().parameters()), EXPECTED_PARAMETERS)
        table = package_table()
        self.assertEqual(table["b_reduced_temporal"]["parameters"], 8_641_408)
        self.assertEqual(table["c_compact"]["parameters"], 3_982_720)
        self.assertEqual(table["b_reduced_temporal"]["package"]["total_bytes"], 127_737_161)
        self.assertEqual(table["c_compact"]["package"]["total_bytes"], 109_102_409)
        self.assertLess(table["c_compact"]["package"]["total_bytes"], 200_000_000)

    def test_candidate_c_structure_and_thread_codes(self):
        report = structural_duplex("c")
        self.assertEqual(report["codebooks"], 8)
        self.assertTrue(report["context_cap_enforced"])
        self.assertTrue(report["cache_unchanged_by_interrupt"])
        self.assertTrue(report["codes_match_second_seed"])
        self.assertFalse(report["semantic_backchannel"])
        self.assertEqual(report["fresh_cache_frames"], 0)

        def codes(threads: int):
            torch.set_num_threads(threads)
            model = ExperimentalDialogue(CANDIDATE_C)
            model.reset_deterministic()
            model.eval()
            cache = initial_cache(model, "stack", 16)
            prev = torch.zeros(1, 8, dtype=torch.long)
            lang = torch.tensor([1])
            user = torch.arange(8).view(1, 8)
            found = []
            for index in range(4):
                result, cache, _ = step_variant(model, (user + index) % 1024, prev, lang, cache, index, "stack")
                prev = result.codes.detach()
                found.append(result.codes.view(-1).tolist())
                self.assertEqual(tuple(result.codes.shape), (1, 8))
            return found

        self.assertEqual(codes(4), codes(8))

    def test_sources_do_not_train(self):
        text = (ROOT / "microduplex" / "md012_review.py").read_text()
        self.assertNotIn("optimizer.step", text)
        self.assertNotIn("torch.optim", text)


if __name__ == "__main__":
    unittest.main()
