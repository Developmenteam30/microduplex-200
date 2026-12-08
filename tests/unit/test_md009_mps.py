"""MD-009 checks that do not replace the timed benchmark."""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, DialogueD1  # noqa: E402
from microduplex.live_pipeline import HOP, DialogueRuntime, MacSpeechPipeline, load_frozen_codec  # noqa: E402
from scripts.md009_mps_feasibility import (  # noqa: E402
    EXPECTED_ADAPTER,
    EXPECTED_CHECKPOINT,
    EXPECTED_DIALOGUE,
    _fresh_models,
    _install_device_rope,
    _move_global_tables,
    _slots,
    _split_matches_variant,
    step_variant,
)


class Md009MpsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _install_device_rope()
        cls.codec = load_frozen_codec()

    def test_frozen_files_and_no_checkpoint_write(self):
        import hashlib

        self.assertEqual(
            hashlib.sha256((ROOT / "microduplex" / "dialogue_d1.py").read_bytes()).hexdigest(),
            EXPECTED_DIALOGUE,
        )
        self.assertEqual(
            hashlib.sha256((ROOT / "microduplex" / "encodec_stream.py").read_bytes()).hexdigest(),
            EXPECTED_ADAPTER,
        )
        checkpoint = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
        self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(), EXPECTED_CHECKPOINT)
        source = (ROOT / "scripts" / "md009_mps_feasibility.py").read_text()
        self.assertNotIn("torch.save", source)
        self.assertIn("torch.mps.synchronize()", source)

    def test_cpu_split_matches_the_stack_step(self):
        model = DialogueD1()
        model.reset_deterministic(20261203)
        model.eval()
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), EXPECTED_PARAMETERS)
        self.assertTrue(_split_matches_variant(model))

    def test_one_mps_step_matches_cpu_codes_when_mps_exists(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS is not available")
        cpu, mps = _fresh_models()
        _move_global_tables("cpu")
        cpu_cache = _slots(cpu, "cpu")
        user = torch.arange(8).view(1, 8)
        prev = torch.zeros(1, 8, dtype=torch.long)
        lang = torch.tensor([3])
        reference, _, _ = step_variant(cpu, user, prev, lang, cpu_cache, 0, "stack")
        _move_global_tables("mps")
        cache = _slots(mps, "mps")
        result, _, _ = step_variant(mps, user.to("mps"), prev.to("mps"), lang.to("mps"), cache, 0, "stack")
        torch.mps.synchronize()
        self.assertTrue(torch.equal(result.codes.detach().cpu(), reference.codes.cpu()))
        self.assertEqual(tuple(result.codes.shape), (1, 8))
        _move_global_tables("cpu")

    def test_partial_samples_remain_pending(self):
        pipeline = MacSpeechPipeline(codec=self.codec, dialogue=DialogueRuntime())
        pipeline.process_user_audio(torch.zeros(100).numpy())
        report = pipeline.flush()
        self.assertEqual(report.pending_samples, 100)
        self.assertEqual(report.emitted_frames, 0)
        self.assertTrue(report.accounted)
        pipeline.reset()
        pipeline.process_user_audio(torch.zeros(2241).numpy())
        report = pipeline.flush()
        self.assertEqual(report.pending_samples, 1)
        self.assertEqual(pipeline.counters.frames, 7)
        self.assertEqual(HOP, 320)


if __name__ == "__main__":
    unittest.main()
