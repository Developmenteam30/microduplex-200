"""Windows safety checks. Disposable models only. Candidate C is not stepped."""

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import DialogueD1  # noqa: E402
from microduplex.external_approval import document_sha256  # noqa: E402
from microduplex.live_pipeline import require_frozen_encodec_checkpoint  # noqa: E402
from microduplex.md023_pipeline import (  # noqa: E402
    current_cpu_percent,
    current_rss_bytes,
    reset_process_cpu_baseline,
)
from microduplex.md028_experiment import (  # noqa: E402
    apply_synthetic_step,
    guarded_optimizer_step,
    new_candidate,
)
from microduplex.md023_integrity import weight_fingerprint  # noqa: E402
from microduplex.project_gate import STATED_DRAFT_SHA256, project_status  # noqa: E402
from microduplex.training_engine import build_optimizer  # noqa: E402


class Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 1, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.linear(inputs)


class Two(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.left = nn.Linear(2, 1, bias=False)
        self.right = nn.Linear(2, 1, bias=False)


def _optimizer(model: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=0.1)


def _tensor_state(optimizer: torch.optim.Optimizer) -> dict:
    copied = {}
    for key, slot in optimizer.state.items():
        copied[key] = {name: value.detach().clone() for name, value in slot.items() if torch.is_tensor(value)}
    return copied


class GradientSafetyTests(unittest.TestCase):
    def test_finite_disposable_gradients_step(self):
        model = Tiny()
        before = model.linear.weight.detach().clone()
        optimizer = _optimizer(model)
        model(torch.ones(1, 2)).sum().backward()
        result = guarded_optimizer_step(model, optimizer, max_norm=1.0)
        self.assertTrue(result["stepped"])
        self.assertTrue(result["gradients_finite"])
        self.assertIsNone(result["reason"])
        self.assertFalse(torch.equal(model.linear.weight, before))

    def test_nan_gradient_does_not_step(self):
        self._reject(float("nan"), "non_finite_gradient")

    def test_infinite_gradient_does_not_step(self):
        self._reject(float("inf"), "non_finite_gradient")

    def _reject(self, fill: float, reason: str) -> None:
        model = Tiny()
        optimizer = _optimizer(model)
        model(torch.ones(1, 2)).sum().backward()
        guarded_optimizer_step(model, optimizer, max_norm=1.0)
        saved = _tensor_state(optimizer)
        weight = model.linear.weight.detach().clone()
        model.linear.weight.grad = torch.full_like(model.linear.weight, fill)
        result = guarded_optimizer_step(model, optimizer, max_norm=1.0)
        self.assertFalse(result["stepped"])
        self.assertFalse(result["gradients_finite"])
        self.assertEqual(result["reason"], reason)
        self.assertTrue(torch.equal(model.linear.weight, weight))
        for key, slot in _tensor_state(optimizer).items():
            for name, value in slot.items():
                self.assertTrue(torch.equal(value, saved[key][name]))

    def test_missing_gradients_do_not_step(self):
        model = Tiny()
        optimizer = _optimizer(model)
        weight = model.linear.weight.detach().clone()
        result = guarded_optimizer_step(model, optimizer, max_norm=1.0)
        self.assertEqual(result["reason"], "missing_gradients")
        self.assertFalse(result["stepped"])
        self.assertTrue(torch.equal(model.linear.weight, weight))
        self.assertEqual(optimizer.state, {})

    def test_all_finite_gradients_on_two_parameters_step(self):
        model = Two()
        before_left = model.left.weight.detach().clone()
        before_right = model.right.weight.detach().clone()
        optimizer = _optimizer(model)
        (model.left(torch.ones(1, 2)) + model.right(torch.ones(1, 2))).sum().backward()
        result = guarded_optimizer_step(model, optimizer, max_norm=1.0)
        self.assertTrue(result["stepped"])
        self.assertTrue(result["gradients_finite"])
        self.assertFalse(torch.equal(model.left.weight, before_left))
        self.assertFalse(torch.equal(model.right.weight, before_right))

    def test_one_missing_gradient_does_not_step(self):
        model = Two()
        optimizer = _optimizer(model)
        inputs = torch.ones(1, 2)
        (model.left(inputs) + model.right(inputs)).sum().backward()
        guarded_optimizer_step(model, optimizer, max_norm=1.0)
        saved = _tensor_state(optimizer)
        left = model.left.weight.detach().clone()
        right = model.right.weight.detach().clone()
        model.zero_grad(set_to_none=True)
        model.left(inputs).sum().backward()
        self.assertIsNone(model.right.weight.grad)
        result = guarded_optimizer_step(model, optimizer, max_norm=1.0)
        self.assertFalse(result["stepped"])
        self.assertEqual(result["reason"], "missing_gradients")
        self.assertTrue(torch.equal(model.left.weight, left))
        self.assertTrue(torch.equal(model.right.weight, right))
        for key, slot in _tensor_state(optimizer).items():
            for name, value in slot.items():
                self.assertTrue(torch.equal(value, saved[key][name]))

    def test_frozen_parameter_without_a_gradient_can_still_step(self):
        model = Two()
        model.right.requires_grad_(False)
        optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=0.1)
        right = model.right.weight.detach().clone()
        model.left(torch.ones(1, 2)).sum().backward()
        self.assertIsNone(model.right.weight.grad)
        result = guarded_optimizer_step(model, optimizer, max_norm=1.0)
        self.assertTrue(result["stepped"])
        self.assertTrue(torch.equal(model.right.weight, right))

    def test_baseline_and_d1_stay_protected(self):
        baseline = new_candidate()
        before = weight_fingerprint(baseline)
        with self.assertRaises(RuntimeError):
            build_optimizer(baseline)
        self.assertEqual(weight_fingerprint(baseline), before)
        frozen = DialogueD1()
        frozen_before = weight_fingerprint(frozen)
        optimizer = torch.optim.SGD(frozen.parameters(), lr=0.1)
        with self.assertRaises(RuntimeError):
            apply_synthetic_step(frozen, optimizer, ROOT)
        self.assertEqual(weight_fingerprint(frozen), frozen_before)
        self.assertEqual(optimizer.state, {})


class ProcessMonitorTests(unittest.TestCase):
    def test_windows_rss_does_not_call_ps(self):
        with mock.patch("microduplex.md023_pipeline.subprocess.check_output", side_effect=AssertionError("ps was called")):
            value = current_rss_bytes()
        self.assertIsInstance(value, int)
        self.assertGreater(value, 0)

    def test_psutil_rss_is_bytes(self):
        with mock.patch("microduplex.md023_pipeline._rss_from_psutil", return_value=123456):
            with mock.patch("microduplex.md023_pipeline.subprocess.check_output", side_effect=AssertionError("ps was called")):
                self.assertEqual(current_rss_bytes(), 123456)

    def test_linux_ps_fallback_converts_kib_to_bytes(self):
        from microduplex.md023_pipeline import _rss_from_ps

        with mock.patch("microduplex.md023_pipeline.sys.platform", "linux"):
            with mock.patch("microduplex.md023_pipeline.subprocess.check_output", return_value="2048\n") as command:
                self.assertEqual(_rss_from_ps(), 2048 * 1024)
        command.assert_called_once()

    def test_windows_ps_helper_does_not_spawn_ps(self):
        from microduplex.md023_pipeline import _rss_from_ps

        with mock.patch("microduplex.md023_pipeline.sys.platform", "win32"):
            with mock.patch("microduplex.md023_pipeline.subprocess.check_output", side_effect=AssertionError("ps was called")):
                self.assertIsNone(_rss_from_ps())

    def test_unavailable_rss_is_none(self):
        with mock.patch("microduplex.md023_pipeline._rss_from_psutil", side_effect=RuntimeError("unavailable")):
            with mock.patch("microduplex.md023_pipeline._rss_from_windows", return_value=None):
                with mock.patch("microduplex.md023_pipeline._rss_from_ps", return_value=None):
                    self.assertIsNone(current_rss_bytes())

    def test_cpu_percent_is_process_delta_and_first_sample_is_unavailable(self):
        reset_process_cpu_baseline()
        samples = iter([1.0, 1.5])

        def reader():
            return next(samples)

        with mock.patch("microduplex.md023_pipeline._process_cpu_seconds", side_effect=reader):
            with mock.patch("microduplex.md023_pipeline.time.monotonic", side_effect=[10.0, 10.5]):
                self.assertIsNone(current_cpu_percent())
                self.assertAlmostEqual(current_cpu_percent(), 100.0)

    def test_cpu_percent_is_none_when_the_clock_is_unavailable(self):
        reset_process_cpu_baseline()
        with mock.patch("microduplex.md023_pipeline._process_cpu_seconds", return_value=None):
            self.assertIsNone(current_cpu_percent())
            self.assertIsNone(current_cpu_percent())


class LineEndingIntegrityTests(unittest.TestCase):
    def test_lf_and_crlf_have_the_same_document_hash(self):
        text = "alpha\nbeta\n"
        lf = text.encode("utf-8")
        crlf = text.replace("\n", "\r\n").encode("utf-8")
        self.assertNotEqual(hashlib.sha256(lf).hexdigest(), hashlib.sha256(crlf).hexdigest())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lf_path = root / "lf.md"
            crlf_path = root / "crlf.md"
            lf_path.write_bytes(lf)
            crlf_path.write_bytes(crlf)
            self.assertEqual(document_sha256(lf_path), hashlib.sha256(lf).hexdigest())
            self.assertEqual(document_sha256(lf_path), document_sha256(crlf_path))

    def test_repository_template_matches_the_stated_hash_and_gates_stay_closed(self):
        self.assertEqual(document_sha256(), STATED_DRAFT_SHA256)
        status = project_status()
        self.assertTrue(status["draft_hash_matches_stated"])
        self.assertFalse(status["training_allowed"])
        self.assertFalse(status["recruitment_allowed"])
        self.assertEqual(status["draft_document_sha256"], STATED_DRAFT_SHA256)


class TrainingEntryTests(unittest.TestCase):
    def test_encodec_checkpoint_contract(self):
        from microduplex.live_pipeline import frozen_encodec_path

        if not frozen_encodec_path().is_file():
            with self.assertRaises(FileNotFoundError) as caught:
                require_frozen_encodec_checkpoint()
            self.assertIn("ENCODEC_CHECKPOINT_MISSING", str(caught.exception))
            return
        self.assertEqual(require_frozen_encodec_checkpoint(), frozen_encodec_path())

    def test_training_script_selects_cpu_and_does_not_run_on_import(self):
        source = (ROOT / "scripts" / "md028_train.py").read_text(encoding="utf-8")
        self.assertIn('device = torch.device("cpu")', source)
        self.assertIn("require_frozen_encodec_checkpoint()", source)
        self.assertNotIn("cuda", source.lower())
        completed = subprocess.run(
            [sys.executable, "-c", "import runpy; runpy.run_path(r'scripts/md028_train.py', run_name='not_main')"],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertNotIn("probe", completed.stdout)

    def test_candidate_configuration_and_parameter_count(self):
        from microduplex.candidate_c_config import configuration_hash, load_config

        loaded = load_config(ROOT / "configs" / "candidate_c_training.yaml")
        self.assertEqual(configuration_hash(), "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220")
        self.assertEqual(loaded["configuration_sha256"], configuration_hash())
        model = new_candidate()
        model.set_max_context(150)
        self.assertEqual(model.parameter_count(), 3_982_720)
        self.assertEqual(model.max_context, 150)


if __name__ == "__main__":
    unittest.main()
