"""Synthetic pipeline checks. Candidate C is not stepped."""

import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.md011_experimental import CANDIDATE_C, ExperimentalDialogue, package_bytes, weight_bytes  # noqa: E402
from microduplex.training_audio import prepare_pair, write_stereo_tone  # noqa: E402
from microduplex.training_batch import collate  # noqa: E402
from microduplex.training_checkpoint import load_disposable, quarantine, save_disposable  # noqa: E402
from microduplex.training_dataset import load_for_training, synthetic_row, validate_row  # noqa: E402
from microduplex.training_engine import DisposableProbe, apply_step, build_optimizer  # noqa: E402
from microduplex.training_eval import conversational_slot  # noqa: E402
from microduplex.training_gate import TrainingDenied, evaluate, request_training  # noqa: E402
from microduplex.training_loss import synthetic_loss  # noqa: E402
from microduplex.training_targets import validate_tokens  # noqa: E402

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Md016PipelineTests(unittest.TestCase):
    def test_gate_denies_even_with_an_environment_variable(self):
        os.environ["MD016_AUTHORIZE_TRAINING"] = "1"
        report = evaluate(ROOT)
        self.assertEqual(report["decision"], "DENY")
        self.assertFalse(report["training_authorized"])
        self.assertEqual([row["id"] for row in report["gates"] if row["passed"]], ["G3"])
        self.assertEqual(len(report["gates"]), 9)
        with self.assertRaises(TrainingDenied):
            request_training(ROOT)
        denied = load_for_training([synthetic_row()], report)
        self.assertEqual(denied["decision"], "DENY")
        self.assertEqual(denied["accepted"], [])

    def test_synthetic_rows_and_audio(self):
        self.assertEqual(validate_row(synthetic_row(), synthetic_only=True), [])
        mimicked = synthetic_row(codec_target_space="mimi")
        self.assertIn("mimi_ids_are_not_encodec", validate_row(mimicked, synthetic_only=True))
        realish = synthetic_row(provenance="switchboard", commercial_use_reference="granted")
        issues = validate_row(realish, synthetic_only=True)
        self.assertIn("not_synthetic", issues)
        self.assertIn("commercial_use", issues)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            user = folder / "user.wav"
            companion = folder / "companion.wav"
            write_stereo_tone(user)
            write_stereo_tone(companion, left=-500, right=800)
            report = prepare_pair(user, companion)
            self.assertEqual(report["issues"], [])
            self.assertTrue(report["synchronized"])
            self.assertFalse(report["real_conversation"])

    def test_tokens_batch_and_loss(self):
        codes = torch.randint(0, 1024, (1, 75, 8))
        self.assertTrue(validate_tokens(codes, samples=24000)["ok"])
        self.assertFalse(validate_tokens(codes, samples=320)["ok"])
        batch = collate(
            [
                {
                    "user_tokens": torch.zeros(2, 8, dtype=torch.long),
                    "companion_tokens": torch.ones(2, 8, dtype=torch.long),
                    "user_activity": torch.tensor([1, 0]),
                    "overlap": None,
                }
            ]
        )
        self.assertIsNone(batch["overlap"])
        self.assertEqual(int(batch["user_activity"][0, 0]), 1)
        logits = torch.randn(1, 2, 8, 1024, requires_grad=True)
        result = synthetic_loss(
            logits,
            torch.randint(0, 1024, (1, 2, 8)),
            torch.ones(1, 2, 8, dtype=torch.bool),
            torch.randn(1, 2, 2, requires_grad=True),
            torch.tensor([[0, 1]]),
            torch.ones(1, 2, dtype=torch.bool),
            torch.randn(1, 2, 2, requires_grad=True),
            torch.tensor([[1, 0]]),
            torch.ones(1, 2, dtype=torch.bool),
            torch.randn(1, 2, 4, requires_grad=True),
            torch.tensor([[0, 3]]),
            torch.ones(1, 2, dtype=torch.bool),
        )
        self.assertTrue(result["finite"])
        self.assertFalse(result["distillation_enabled"])
        result["loss"].backward()
        self.assertIsNotNone(logits.grad)
        empty = synthetic_loss(
            logits.detach(),
            torch.full((1, 2, 8), 99),
            torch.zeros(1, 2, 8, dtype=torch.bool),
            torch.randn(1, 2, 2),
            torch.full((1, 2), 7),
            torch.zeros(1, 2, dtype=torch.bool),
            torch.randn(1, 2, 2),
            torch.full((1, 2), 7),
            torch.zeros(1, 2, dtype=torch.bool),
            torch.randn(1, 2, 4),
            torch.full((1, 2), 9),
            torch.zeros(1, 2, dtype=torch.bool),
        )
        self.assertEqual(empty["terms"]["codes"]["count"], 0)
        self.assertEqual(empty["terms"]["overlap"]["status"], "absent")
        with self.assertRaises(ValueError):
            synthetic_loss(
                torch.zeros(1, 2, 8, 1024),
                torch.zeros(1, 2, 8, dtype=torch.long),
                torch.zeros(1, 2, 8, dtype=torch.bool),
                torch.zeros(1, 2, 2),
                torch.tensor([[2, 0]]),
                torch.ones(1, 2, dtype=torch.bool),
                torch.zeros(1, 2, 2),
                torch.zeros(1, 2, dtype=torch.long),
                torch.zeros(1, 2, dtype=torch.bool),
                torch.zeros(1, 2, 4),
                torch.zeros(1, 2, dtype=torch.long),
                torch.zeros(1, 2, dtype=torch.bool),
            )

    def test_disposable_step_and_candidate_c_refusal(self):
        probe = DisposableProbe()
        before = probe.map.weight.detach().clone()
        optimizer = build_optimizer(probe)
        prediction = probe(torch.ones(1, 2))
        (prediction.pow(2).mean()).backward()
        stepped = apply_step(probe, optimizer)
        self.assertTrue(stepped["stepped"])
        self.assertFalse(torch.equal(probe.map.weight, before))
        candidate = ExperimentalDialogue(CANDIDATE_C)
        snapshot = [parameter.detach().clone() for parameter in candidate.parameters()]
        with self.assertRaises(RuntimeError):
            build_optimizer(candidate)
        self.assertTrue(all(torch.equal(parameter, saved) for parameter, saved in zip(candidate.parameters(), snapshot)))
        self.assertEqual(candidate.parameter_count(), 3_982_720)
        self.assertEqual(package_bytes(weight_bytes(candidate))["total_bytes"], 109_102_409)
        self.assertFalse(conversational_slot()["scored"])

    def test_checkpoint_roundtrip_and_frozen_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            probe = DisposableProbe()
            path = folder / "probe.pt"
            meta = save_disposable(path, probe, seed=20261207)
            self.assertFalse(meta["trained"])
            other = DisposableProbe()
            loaded = load_disposable(path, other)
            self.assertEqual(loaded["state_sha256"], meta["state_sha256"])
            moved = quarantine(path, folder / "quarantine")
            self.assertFalse(moved["unlearning_claimed"])
            self.assertTrue(Path(moved["quarantined"]).is_file())
            with self.assertRaises(RuntimeError):
                save_disposable(folder / "candidate_c.pt", probe, seed=1)
        self.assertEqual(_sha(ROOT / "microduplex" / "dialogue_d1.py"), "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa")
        self.assertEqual(_sha(ROOT / "microduplex" / "encodec_stream.py"), "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953")
        self.assertEqual(_sha(CHECKPOINT), "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf")
        text = (ROOT / "configs" / "candidate_c_training.yaml").read_text(encoding="utf-8")
        self.assertIn("configuration_sha256: f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220", text)
        self.assertNotIn("f42d1fda449a2da990a27c5a510c6951f30e0b56ebdc17561a35142047e34220", text)


if __name__ == "__main__":
    unittest.main()
