"""MD-028 synthetic feasibility checks. They do not open the real-data gate."""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import DialogueD1  # noqa: E402
from microduplex.md011_experimental import package_bytes, weight_bytes  # noqa: E402
from microduplex.md020_candidate import UntrainedCandidate  # noqa: E402
from microduplex.md023_integrity import frozen_report, weight_fingerprint  # noqa: E402
from microduplex.md028_authorization import (  # noqa: E402
    SyntheticExperimentDenied,
    assert_synthetic_experiment,
    governance,
)
from microduplex.md028_experiment import (  # noqa: E402
    apply_synthetic_step,
    build_example,
    build_synthetic_optimizer,
    evaluate_split,
    forward_loss,
    load_experiment,
    new_candidate,
    render_pattern,
    save_experiment,
)
from microduplex.md028_experiment import PATTERNS  # noqa: E402
from microduplex.project_gate import project_status  # noqa: E402
from microduplex.training_engine import build_optimizer  # noqa: E402
from microduplex.training_gate import TrainingDenied, evaluate, request_training  # noqa: E402
from microduplex.training_targets import validate_tokens  # noqa: E402


def _example(frames: int = 4) -> dict:
    tokens = torch.arange(frames * 8, dtype=torch.long).remainder(1024).view(frames, 8)
    companion = torch.arange(frames * 8, dtype=torch.long).remainder(1024).view(frames, 8).add(3).remainder(1024)
    shifted = torch.zeros_like(companion)
    shifted[1:] = companion[:-1]
    return {
        "name": "unit",
        "split": "train",
        "user_tokens": tokens,
        "companion_tokens": companion,
        "companion_input": shifted,
        "teacher_codes": companion.clone(),
        "user_activity": torch.tensor([1, 0, 1, 0], dtype=torch.long)[:frames],
        "companion_activity": torch.tensor([0, 1, 1, 0], dtype=torch.long)[:frames],
        "turn": torch.tensor([3, 2, 1, 0], dtype=torch.long)[:frames],
        "language_id": 3,
    }


class SyntheticTrainingTests(unittest.TestCase):
    def test_real_data_gate_stays_closed(self):
        report = evaluate(ROOT)
        self.assertEqual(report["decision"], "DENY")
        self.assertFalse(report["training_authorized"])
        self.assertFalse(report["real_training_executed"])
        with self.assertRaises(TrainingDenied):
            request_training(ROOT)
        status = project_status()
        self.assertEqual(status["status"], "PROJECT_ACTIVE")
        self.assertFalse(status["project_hold"])
        self.assertTrue(status["training_blocked"])
        self.assertFalse(status["training_allowed"])
        self.assertFalse(status["recruitment_allowed"])
        self.assertFalse(status["external_dataset_downloads_enabled"])
        allowed = assert_synthetic_experiment(ROOT)
        self.assertTrue(allowed["SYNTHETIC_TRAINING_EXPERIMENT_AUTHORIZED"])
        self.assertFalse(allowed["TRAINING_AUTHORIZED"])
        self.assertFalse(governance(ROOT, synthetic_training_executed=False)["REAL_DATA_TRAINING_AUTHORIZED"])

    def test_pattern_labels_and_encoder_contract(self):
        from microduplex.live_pipeline import load_frozen_codec

        rendered = render_pattern(PATTERNS[4], frames=150)
        self.assertEqual(int(rendered["user_activity"].sum()), 75)
        self.assertEqual(int(rendered["companion_activity"].sum()), 75)
        self.assertEqual(int((rendered["turn"][:75] == 3).sum()), 75)
        self.assertEqual(int((rendered["turn"][75:] == 2).sum()), 75)
        codec = load_frozen_codec()
        first = build_example(codec, PATTERNS[0], frames=8)
        second = build_example(codec, PATTERNS[0], frames=8)
        self.assertTrue(torch.equal(first["user_tokens"], second["user_tokens"]))
        self.assertTrue(torch.equal(first["companion_tokens"], second["companion_tokens"]))
        report = validate_tokens(first["user_tokens"].view(1, -1, 8), samples=int(first["user_tokens"].shape[0]) * 320)
        self.assertTrue(report["ok"], report)
        self.assertEqual(int(first["teacher_codes"].shape[-1]), 8)
        self.assertGreaterEqual(int(first["teacher_codes"].min()), 0)
        self.assertLess(int(first["teacher_codes"].max()), 1024)

    def test_forward_backward_and_baseline_isolation(self):
        baseline = new_candidate()
        experiment = new_candidate()
        experiment.load_state_dict(baseline.state_dict())
        before = weight_fingerprint(baseline)
        example = _example()
        losses = forward_loss(experiment, example, torch.device("cpu"))
        self.assertTrue(losses["finite"])
        self.assertEqual(tuple(losses["output"]["code_logits"].shape), (1, 4, 8, 1024))
        losses["loss"].backward()
        grads = [parameter.grad for parameter in experiment.parameters() if parameter.grad is not None]
        self.assertTrue(grads)
        self.assertGreater(float(sum(grad.abs().sum().item() for grad in grads)), 0.0)
        with self.assertRaises(RuntimeError):
            build_optimizer(experiment)
        optimizer = build_synthetic_optimizer(experiment, ROOT)
        apply_synthetic_step(experiment, optimizer, ROOT)
        self.assertNotEqual(weight_fingerprint(experiment), before)
        self.assertEqual(weight_fingerprint(baseline), before)
        self.assertEqual(UntrainedCandidate().optimizer_steps, 0)
        with self.assertRaises(RuntimeError):
            build_synthetic_optimizer(DialogueD1(), ROOT)

    def test_held_out_eval_does_not_step(self):
        model = new_candidate()
        model.set_max_context(4)
        before = weight_fingerprint(model)
        report = evaluate_split(model, [_example(), _example()], torch.device("cpu"))
        self.assertTrue(report["finite"])
        self.assertEqual(report["examples"], 2)
        self.assertEqual(weight_fingerprint(model), before)

    def test_checkpoint_reload_and_package(self):
        model = new_candidate()
        model.set_max_context(4)
        example = _example()
        losses = forward_loss(model, example, torch.device("cpu"))
        losses["loss"].backward()
        apply_synthetic_step(model, build_synthetic_optimizer(model, ROOT), ROOT)
        trained = forward_loss(model, example, torch.device("cpu"))
        path_name = "unit_checkpoint.pt"
        saved = save_experiment(ROOT, model, {"seed": 1, "optimizer_steps": 1}, name=path_name)
        reloaded, _payload = load_experiment(ROOT, name=path_name)
        reloaded.set_max_context(4)
        again = forward_loss(reloaded, example, torch.device("cpu"))
        gap = float((trained["output"]["code_logits"].detach() - again["output"]["code_logits"].detach()).abs().max())
        self.assertLess(gap, 1e-5)
        Path(saved["path"]).unlink()
        packaged = package_bytes(weight_bytes(model))
        self.assertEqual(packaged["total_bytes"], 109_102_409)
        self.assertEqual(packaged["remaining_bytes"], 90_897_591)
        report = frozen_report()
        self.assertTrue(report["checkpoint_unchanged"])
        self.assertTrue(report["adapter_unchanged"])
        self.assertTrue(report["dialogue_d1_unchanged"])
        self.assertTrue(report["configuration_unchanged"])
        self.assertEqual(UntrainedCandidate().optimizer_steps, 0)

    def test_missing_authorization_is_denied(self):
        with self.assertRaises(SyntheticExperimentDenied):
            assert_synthetic_experiment(ROOT / "tests")
