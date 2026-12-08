"""MD-013 readiness checks. No training and no frozen-file edits."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.candidate_c_checkpoint import load_random_baseline, provenance_allows, save_random_baseline  # noqa: E402
from microduplex.candidate_c_config import load_config, matches_implementation  # noqa: E402
from microduplex.candidate_c_loss_check import run_checks  # noqa: E402
from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, DialogueD1  # noqa: E402
from microduplex.md011_experimental import CANDIDATE_C, ENCODEC_BYTES, ExperimentalDialogue, package_bytes, weight_bytes  # noqa: E402

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Md013ReadinessTests(unittest.TestCase):
    def test_frozen_assets_and_package(self):
        self.assertEqual(_sha(ROOT / "microduplex" / "dialogue_d1.py"), "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa")
        self.assertEqual(_sha(ROOT / "microduplex" / "encodec_stream.py"), "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953")
        self.assertEqual(_sha(CHECKPOINT), "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf")
        self.assertEqual(CHECKPOINT.stat().st_size, ENCODEC_BYTES)
        self.assertEqual(sum(parameter.numel() for parameter in DialogueD1().parameters()), EXPECTED_PARAMETERS)
        model = ExperimentalDialogue(CANDIDATE_C)
        self.assertEqual(model.parameter_count(), 3_982_720)
        self.assertEqual(package_bytes(weight_bytes(model))["total_bytes"], 109_102_409)
        loaded = load_config(ROOT / "configs" / "candidate_c_training.yaml")
        self.assertTrue(matches_implementation(loaded, model.parameter_count()))
        self.assertEqual(loaded["configuration_sha256"], "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220")
        self.assertFalse(loaded["replaces_d1"])

    def test_loss_and_baseline_checkpoint(self):
        report = run_checks()
        self.assertTrue(report["shapes_match"])
        self.assertTrue(report["teacher_force_book0_unchanged"])
        self.assertTrue(report["teacher_force_book1_changes"])
        self.assertEqual(report["backward_parameters_changed"], 0)
        self.assertEqual(report["parameters_with_grad"], 67)
        self.assertEqual(report["empty_mask_supervised_terms"], 0)
        self.assertTrue(report["empty_mask_does_not_require_grad"])
        self.assertTrue(report["invalid_activity_rejected"])
        self.assertTrue(report["mimi_ids_rejected"])
        self.assertTrue(report["distill_width_mismatch_rejected"])
        self.assertEqual(report["distill_default_weight"], 0.0)
        self.assertFalse(report["optimizer_step"])
        self.assertFalse(report["loss_coefficients_tuned"])
        self.assertFalse(
            provenance_allows("candidate_c_trained", {"training_authorized": False, "optimizer_steps": 0})
        )
        model = ExperimentalDialogue(CANDIDATE_C)
        model.reset_deterministic()
        before = [parameter.detach().clone() for parameter in model.parameters()]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.pt"
            meta = save_random_baseline(
                path,
                model,
                assets={"encodec_sha256": "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf", "adapter_sha256": "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953"},
                environment={"pytorch_threads": 4},
            )
            other = ExperimentalDialogue(CANDIDATE_C)
            loaded = load_random_baseline(path, other)
        self.assertEqual(loaded["state"], "candidate_c_random_baseline")
        self.assertFalse(loaded["trained"])
        self.assertEqual(loaded["state_sha256"], meta["state_sha256"])
        self.assertTrue(all(torch.equal(parameter, snapshot) for parameter, snapshot in zip(model.parameters(), before)))

    def test_sources_do_not_train(self):
        for name in (
            "candidate_c_config.py",
            "candidate_c_checkpoint.py",
            "candidate_c_probe.py",
            "candidate_c_loss_check.py",
        ):
            text = (ROOT / "microduplex" / name).read_text(encoding="utf-8")
            self.assertNotIn("optimizer.step", text)
            self.assertNotIn("torch.optim", text)


if __name__ == "__main__":
    unittest.main()
