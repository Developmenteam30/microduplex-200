"""MD-010 readiness checks. No optimizer step and no real labels."""

import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.checkpoint_io import load_readiness, save_readiness  # noqa: E402
from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, DialogueD1  # noqa: E402
from microduplex.joint_loss import (  # noqa: E402
    assert_hard_targets_from_encodec,
    assert_same_codec_ids,
    encodec_frames_per_teacher_frame,
    joint_loss,
)
from microduplex.train_forward import sequence_forward  # noqa: E402
from microduplex.train_manifest import accept_training_rows, screen_row  # noqa: E402


def _row(**overrides):
    row = {
        "source": "recording",
        "split": "train",
        "language": "hindi",
        "sample_rate": 24000,
        "channels": 2,
        "user_speaker": "a",
        "companion_speaker": "b",
        "recording_id": "rec-1",
        "consent_status": "approved",
        "withdrawal_status": "active",
        "consent_id": "consent-1",
        "labels": {
            "codes": True,
            "user_activity": True,
            "companion_activity": True,
            "turn": True,
            "overlap": True,
            "interruption": True,
            "backchannel": True,
        },
    }
    row.update(overrides)
    return row


class Md010ReadinessTests(unittest.TestCase):
    def test_masks_ignore_unlabeled_frames_and_missing_targets_raise(self):
        torch.manual_seed(4)
        logits = torch.randn(2, 4, 8, 1024)
        targets = torch.randint(0, 1024, (2, 4, 8))
        mask = torch.ones(2, 4, 8, dtype=torch.bool)
        mask[:, 3, :] = False
        user_logits = torch.randn(2, 4, 2)
        user_targets = torch.randint(0, 2, (2, 4))
        user_mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.bool)
        companion_logits = torch.randn(2, 4, 2)
        companion_targets = torch.randint(0, 2, (2, 4))
        turn_logits = torch.randn(2, 4, 4)
        turn_targets = torch.randint(0, 4, (2, 4))
        turn_mask = user_mask.clone()
        full = joint_loss(
            logits, targets, mask,
            user_logits, user_targets, user_mask,
            companion_logits, companion_targets, user_mask,
            turn_logits, turn_targets, turn_mask,
        )
        trimmed = joint_loss(
            logits[:, :3], targets[:, :3], mask[:, :3],
            user_logits, user_targets, user_mask,
            companion_logits, companion_targets, user_mask,
            turn_logits, turn_targets, turn_mask,
        )
        self.assertTrue(torch.allclose(full["loss"], trimmed["loss"], atol=1e-5))
        self.assertGreater(full["supervised_terms"], 0)
        with self.assertRaises(ValueError):
            joint_loss(
                None, None, None,
                user_logits, user_targets, user_mask,
                companion_logits, companion_targets, user_mask,
                turn_logits, turn_targets, turn_mask,
            )
        empty_mask = torch.zeros_like(mask)
        unlabeled = joint_loss(
            logits, targets, empty_mask,
            user_logits, user_targets, torch.zeros_like(user_mask),
            companion_logits, companion_targets, torch.zeros_like(user_mask),
            turn_logits, turn_targets, torch.zeros_like(turn_mask),
            term_weights={"codes": 1, "user_activity": 1, "companion_activity": 1, "turn": 1, "distill": 0},
        )
        self.assertEqual(unlabeled["supervised_terms"], 0)
        self.assertEqual(float(unlabeled["loss"]), 0.0)
        self.assertEqual(unlabeled["terms"]["codes"]["status"], "unlabeled")

    def test_codec_ids_are_not_compared_across_quantizers(self):
        self.assertEqual(encodec_frames_per_teacher_frame(), 6)
        assert_hard_targets_from_encodec("encodec")
        assert_same_codec_ids("encodec", "encodec")
        with self.assertRaises(ValueError):
            assert_same_codec_ids("mimi", "encodec")
        with self.assertRaises(ValueError):
            assert_hard_targets_from_encodec("mimi")

    def test_optional_distill_is_absent_without_a_teacher_tensor(self):
        logits = torch.randn(1, 2, 8, 1024)
        targets = torch.randint(0, 1024, (1, 2, 8))
        mask = torch.ones(1, 2, 8, dtype=torch.bool)
        user_logits = torch.zeros(1, 2, 2)
        user_targets = torch.zeros(1, 2, dtype=torch.long)
        frame = torch.ones(1, 2, dtype=torch.bool)
        turn_logits = torch.zeros(1, 2, 4)
        turn_targets = torch.zeros(1, 2, dtype=torch.long)
        result = joint_loss(
            logits, targets, mask,
            user_logits, user_targets, frame,
            user_logits, user_targets, frame,
            turn_logits, turn_targets, frame,
        )
        self.assertEqual(result["terms"]["distill"]["status"], "absent")
        hidden = torch.randn(1, 2, 512)
        distilled = joint_loss(
            logits, targets, mask,
            user_logits, user_targets, frame,
            user_logits, user_targets, frame,
            turn_logits, turn_targets, frame,
            student_hidden=hidden,
            teacher_hidden=hidden,
            distill_mask=frame,
            term_weights={"codes": 0, "user_activity": 0, "companion_activity": 0, "turn": 0, "distill": 1},
        )
        self.assertEqual(distilled["terms"]["distill"]["status"], "labeled")
        self.assertEqual(distilled["terms"]["distill"]["mean"], 0.0)

    def test_manifest_rejects_leaks_and_synthetic_rows(self):
        clean = accept_training_rows([_row(), _row(split="validation", recording_id="rec-2", user_speaker="c", companion_speaker="d")])
        self.assertEqual(clean["accepted"], 2)
        self.assertEqual(clean["leaks"], [])
        leaked = accept_training_rows([
            _row(),
            _row(split="validation", recording_id="rec-2"),
        ])
        self.assertEqual(leaked["accepted"], 0)
        self.assertTrue(leaked["leaks"])
        synthetic = _row(source="synthetic", consent_id="synthetic-harness", recording_id="syn-1")
        self.assertIn("synthetic_not_trainable", screen_row(synthetic, allow_synthetic=False))
        self.assertEqual(screen_row(synthetic, allow_synthetic=True), [])

    def test_sequence_matches_the_cached_temporal_step(self):
        model = DialogueD1()
        model.reset_deterministic()
        model.eval()
        user = torch.randint(0, 1024, (1, 3, 8))
        companion = torch.randint(0, 1024, (1, 3, 8))
        language = torch.tensor([[0, 1, 2]])
        with torch.no_grad():
            sequence = sequence_forward(model, user, companion, language, companion)["hidden"]
            stepped = []
            for index in range(3):
                hidden, _heads = model.temporal_step(user[:, index, :], companion[:, index, :], language[:, index])
                stepped.append(hidden)
        stacked = torch.stack(stepped, dim=1)
        self.assertTrue(torch.allclose(sequence, stacked, atol=1e-5, rtol=1e-5))

    def test_backward_does_not_change_weights_and_checkpoint_roundtrips(self):
        model = DialogueD1()
        model.reset_deterministic()
        model.train()
        before = [parameter.detach().clone() for parameter in model.parameters()]
        user = torch.randint(0, 1024, (1, 2, 8))
        language = torch.zeros(1, 2, dtype=torch.long)
        outputs = sequence_forward(model, user, user, language, user)
        loss = joint_loss(
            outputs["code_logits"], user, torch.ones(1, 2, 8, dtype=torch.bool),
            outputs["user_activity"], torch.zeros(1, 2, dtype=torch.long), torch.ones(1, 2, dtype=torch.bool),
            outputs["companion_activity"], torch.ones(1, 2, dtype=torch.long), torch.ones(1, 2, dtype=torch.bool),
            outputs["turn_mode"], torch.zeros(1, 2, dtype=torch.long), torch.ones(1, 2, dtype=torch.bool),
        )["loss"]
        loss.backward()
        for parameter, snapshot in zip(model.parameters(), before):
            self.assertTrue(torch.equal(parameter, snapshot))
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), EXPECTED_PARAMETERS)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "readiness.pt"
            meta = save_readiness(path, model)
            self.assertFalse(meta["trained"])
            self.assertIsNone(meta["optimizer"])
            other = DialogueD1()
            loaded = load_readiness(path, other)
            self.assertEqual(loaded["state_sha256"], meta["state_sha256"])
            for left, right in zip(model.parameters(), other.parameters()):
                self.assertTrue(torch.equal(left, right))

    def test_sources_do_not_step_an_optimizer(self):
        for name in ("joint_loss.py", "train_forward.py", "train_manifest.py", "checkpoint_io.py", "hardware_probe.py"):
            text = (ROOT / "microduplex" / name).read_text()
            self.assertNotIn("optimizer.step", text)
            self.assertNotIn("torch.optim", text)


if __name__ == "__main__":
    unittest.main()
