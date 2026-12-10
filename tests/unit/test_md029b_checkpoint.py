"""MD-029B checkpoint validation. Loads and evaluates. Does not train."""

import hashlib
import platform
import subprocess
import sys
import unittest
from importlib.metadata import version
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.candidate_c_config import configuration_hash  # noqa: E402
from microduplex.dialogue_d1 import INIT_SEED, DialogueD1  # noqa: E402
from microduplex.live_pipeline import (  # noqa: E402
    FROZEN_ENCODEC_BYTES,
    FROZEN_ENCODEC_SHA256,
    load_frozen_codec,
    require_frozen_encodec_checkpoint,
)
from microduplex.md023_integrity import sha256_file, weight_fingerprint  # noqa: E402
from microduplex.md028_experiment import (  # noqa: E402
    CONTEXT_FRAMES,
    evaluate_split,
    experiment_path,
    forward_loss,
    generate_dataset,
    load_experiment,
    new_candidate,
    parameter_delta,
)
from microduplex.project_gate import project_status  # noqa: E402

CHECKPOINT_BYTES = 15_952_034
CHECKPOINT_SHA256 = "8cd57e5ad58a956bbf857a7832faa172c7f0c39bc4ed82bc893517f1d0f5a339"
TRAINED_FINGERPRINT = "490aefcca8ed284c33b25e2c3b2a4d0c42a453c509b36aea5ecaac9ba56090a3"
BASELINE_FINGERPRINT = "91de50bc32501a930bc60c7b5c8a644005c906d23e58724c363cbbc5c2fd5cd9"
CONFIGURATION_SHA256 = "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220"
DATASET_FINGERPRINT = "9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af"
D1_BLOB_SHA256 = "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa"
ADAPTER_BLOB_SHA256 = "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953"
LOGIT_TOLERANCE = 0.0

REPORTED = {
    "train": {
        "loss": 7.242163360118866,
        "token_accuracy": 0.3314583333333333,
        "terms": {
            "backchannel": 0.0,
            "codes": 6.72689813375473,
            "companion_activity": 0.6302783414721489,
            "distill": 0.0,
            "interruption": 0.0,
            "overlap": 0.0,
            "turn": 1.2910406589508057,
            "user_activity": 0.6550070866942406,
        },
    },
    "validation": {
        "loss": 7.309709787368774,
        "token_accuracy": 0.22104166666666664,
        "terms": {
            "backchannel": 0.0,
            "codes": 6.7770984172821045,
            "companion_activity": 0.667257085442543,
            "distill": 0.0,
            "interruption": 0.0,
            "overlap": 0.0,
            "turn": 1.327763170003891,
            "user_activity": 0.6680367738008499,
        },
    },
}


def _git_blob_sha256(relative: str) -> str:
    completed = subprocess.run(
        ["git", "cat-file", "blob", f"HEAD:{relative}"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return hashlib.sha256(completed.stdout).hexdigest()


def _file_identity(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise RuntimeError(reason)


def _deltas(measured: dict, reported: dict) -> dict:
    return {
        "loss": measured["loss"] - reported["loss"],
        "token_accuracy": measured["token_accuracy"] - reported["token_accuracy"],
        "terms": {name: measured["terms"][name] - reported["terms"][name] for name in reported["terms"]},
    }


class CheckpointValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        path = experiment_path(ROOT, "checkpoint.pt")
        before = _file_identity(path)
        _require(before["bytes"] == CHECKPOINT_BYTES, f"checkpoint size {before['bytes']}")
        _require(before["sha256"] == CHECKPOINT_SHA256, f"checkpoint sha256 {before['sha256']}")
        encodec_before = require_frozen_encodec_checkpoint()
        baseline = new_candidate()
        baseline_fingerprint = weight_fingerprint(baseline)
        baseline_state = {key: value.detach().cpu().clone() for key, value in baseline.state_dict().items()}
        _require(baseline.parameter_count() == 3_982_720, "baseline parameter count")
        frozen = DialogueD1()
        frozen.reset_deterministic(INIT_SEED)
        d1_fingerprint = weight_fingerprint(frozen)
        d1_state = {key: value.detach().cpu().clone() for key, value in frozen.state_dict().items()}
        d1_parameters = sum(parameter.numel() for parameter in frozen.parameters())
        _require(d1_parameters == 26_114_816, f"d1 parameter count {d1_parameters}")
        model, payload = load_experiment(ROOT)
        _require(payload.get("format") == "md028-synthetic-experiment-1", "format")
        _require(payload.get("synthetic") is True, "synthetic")
        _require(payload.get("real_data") is False, "real_data")
        _require(payload.get("real_training_executed") is False, "real_training_executed")
        _require(payload.get("natural_speech") is False, "natural_speech")
        _require(payload.get("language_competence") is False, "language_competence")
        _require(payload.get("architecture") == "c_compact", "architecture")
        _require(payload.get("configuration_sha256") == CONFIGURATION_SHA256, "stored configuration")
        _require(configuration_hash() == CONFIGURATION_SHA256, "live configuration")
        _require(model.parameter_count() == 3_982_720, "loaded parameter count")
        _require(model.shape.name == "c_compact", "loaded architecture")
        loaded_fingerprint = weight_fingerprint(model)
        _require(loaded_fingerprint == TRAINED_FINGERPRINT, f"loaded fingerprint {loaded_fingerprint}")
        _require(payload.get("state_sha256") == TRAINED_FINGERPRINT, "stored fingerprint")
        _require(weight_fingerprint(baseline) == baseline_fingerprint, "baseline changed during load")
        _require(parameter_delta(baseline_state, baseline) == 0.0, "baseline weights changed during load")
        _require(weight_fingerprint(frozen) == d1_fingerprint, "d1 changed during load")
        _require(parameter_delta(d1_state, frozen) == 0.0, "d1 weights changed during load")
        print(
            "MD029B_LOADED",
            f"trained={loaded_fingerprint}",
            f"baseline={baseline_fingerprint}",
            f"expected_baseline={BASELINE_FINGERPRINT}",
            f"d1={d1_fingerprint}",
            f"parameters={model.parameter_count()}",
        )
        _require(baseline_fingerprint == BASELINE_FINGERPRINT, f"baseline fingerprint {baseline_fingerprint}")
        codec = load_frozen_codec()
        dataset = generate_dataset(codec, CONTEXT_FRAMES)
        _require(dataset["fingerprint"] == DATASET_FINGERPRINT, f"dataset fingerprint {dataset['fingerprint']}")
        _require(dataset["example_count"] == 12, "example count")
        _require(dataset["train_count"] == 8, "train count")
        _require(dataset["validation_count"] == 4, "validation count")
        model.set_max_context(CONTEXT_FRAMES)
        _require(weight_fingerprint(model) == TRAINED_FINGERPRINT, "fingerprint changed with context")
        device = torch.device("cpu")
        train = evaluate_split(model, dataset["train"], device)
        validation = evaluate_split(model, dataset["validation"], device)
        _require(model.training is False, "model left training mode")
        _require(train["finite"] is True and validation["finite"] is True, "non-finite evaluation")
        _require(train["examples"] == 8 and validation["examples"] == 4, "evaluation example counts")
        example = dataset["train"][0]
        _require(example["name"] == "both_silence", example["name"])
        with torch.no_grad():
            first = forward_loss(model, example, device)["output"]["code_logits"]
            second = forward_loss(model, example, device)["output"]["code_logits"]
        logit_gap = float((first - second).abs().max().item())
        _require(logit_gap <= LOGIT_TOLERANCE, f"logit gap {logit_gap}")
        _require(model.training is False, "repeated inference left eval mode")
        after = _file_identity(path)
        encodec_after = require_frozen_encodec_checkpoint()
        _require(after == before, f"checkpoint changed {after}")
        _require(encodec_after == encodec_before, "encodec path changed")
        _require(encodec_after.stat().st_size == FROZEN_ENCODEC_BYTES, "encodec size")
        _require(sha256_file(encodec_after) == FROZEN_ENCODEC_SHA256, "encodec hash")
        _require(weight_fingerprint(baseline) == BASELINE_FINGERPRINT, "baseline changed")
        _require(parameter_delta(baseline_state, baseline) == 0.0, "baseline weights changed")
        _require(weight_fingerprint(frozen) == d1_fingerprint, "d1 fingerprint changed")
        _require(parameter_delta(d1_state, frozen) == 0.0, "d1 weights changed")
        status = project_status()
        _require(status["training_allowed"] is False, "training_allowed")
        _require(status["recruitment_allowed"] is False, "recruitment_allowed")
        cls.report = {
            "checkpoint_before": before,
            "checkpoint_after": after,
            "encodec": str(encodec_after),
            "baseline_fingerprint": baseline_fingerprint,
            "trained_fingerprint": loaded_fingerprint,
            "baseline_to_loaded_max_abs": parameter_delta(baseline_state, model),
            "d1_parameters": d1_parameters,
            "d1_fingerprint": d1_fingerprint,
            "d1_blob_sha256": _git_blob_sha256("microduplex/dialogue_d1.py"),
            "adapter_blob_sha256": _git_blob_sha256("microduplex/encodec_stream.py"),
            "d1_worktree_sha256": sha256_file(ROOT / "microduplex" / "dialogue_d1.py"),
            "adapter_worktree_sha256": sha256_file(ROOT / "microduplex" / "encodec_stream.py"),
            "payload": {key: payload.get(key) for key in (
                "format", "synthetic", "real_data", "real_training_executed",
                "natural_speech", "language_competence", "architecture",
                "configuration_sha256", "state_sha256",
            )},
            "parameters": model.parameter_count(),
            "training_mode_after_eval": model.training,
            "dataset_fingerprint": dataset["fingerprint"],
            "counts": (dataset["example_count"], dataset["train_count"], dataset["validation_count"]),
            "train": train,
            "validation": validation,
            "train_delta": _deltas(train, REPORTED["train"]),
            "validation_delta": _deltas(validation, REPORTED["validation"]),
            "example": example["name"],
            "logit_gap": logit_gap,
            "threads": torch.get_num_threads(),
            "training_allowed": status["training_allowed"],
            "recruitment_allowed": status["recruitment_allowed"],
        }
        print("MD029B", cls.report["payload"])
        print("MD029B_TRAIN", {key: train[key] for key in ("loss", "token_accuracy", "finite", "examples")}, train["terms"])
        print("MD029B_VALIDATION", {key: validation[key] for key in ("loss", "token_accuracy", "finite", "examples")}, validation["terms"])
        print("MD029B_DELTAS", cls.report["train_delta"], cls.report["validation_delta"])
        print(
            "MD029B_IDENTITY",
            f"logit_gap={logit_gap!r}",
            f"baseline_to_loaded_max_abs={cls.report['baseline_to_loaded_max_abs']!r}",
            f"d1_fingerprint={d1_fingerprint}",
            f"d1_blob={cls.report['d1_blob_sha256']}",
            f"adapter_blob={cls.report['adapter_blob_sha256']}",
            f"d1_worktree={cls.report['d1_worktree_sha256']}",
            f"adapter_worktree={cls.report['adapter_worktree_sha256']}",
            f"threads={cls.report['threads']}",
        )

    def test_checkpoint_size_and_hash_match_before_and_after(self):
        self.assertEqual(self.report["checkpoint_before"]["bytes"], CHECKPOINT_BYTES)
        self.assertEqual(self.report["checkpoint_before"]["sha256"], CHECKPOINT_SHA256)
        self.assertEqual(self.report["checkpoint_after"], self.report["checkpoint_before"])

    def test_loader_restores_metadata_architecture_and_fingerprint(self):
        payload = self.report["payload"]
        self.assertEqual(payload["format"], "md028-synthetic-experiment-1")
        self.assertTrue(payload["synthetic"])
        self.assertFalse(payload["real_data"])
        self.assertFalse(payload["real_training_executed"])
        self.assertFalse(payload["natural_speech"])
        self.assertFalse(payload["language_competence"])
        self.assertEqual(payload["architecture"], "c_compact")
        self.assertEqual(payload["configuration_sha256"], CONFIGURATION_SHA256)
        self.assertEqual(payload["state_sha256"], TRAINED_FINGERPRINT)
        self.assertEqual(self.report["parameters"], 3_982_720)
        self.assertEqual(self.report["trained_fingerprint"], TRAINED_FINGERPRINT)
        self.assertFalse(self.report["training_mode_after_eval"])

    def test_dataset_fingerprint_and_split_counts(self):
        self.assertEqual(self.report["dataset_fingerprint"], DATASET_FINGERPRINT)
        self.assertEqual(self.report["counts"], (12, 8, 4))

    def test_both_splits_are_finite_and_repeated_logits_match(self):
        self.assertTrue(self.report["train"]["finite"])
        self.assertTrue(self.report["validation"]["finite"])
        self.assertLessEqual(self.report["logit_gap"], LOGIT_TOLERANCE)
        self.assertEqual(self.report["example"], "both_silence")

    def test_baseline_d1_encodec_and_gates_stay_unchanged(self):
        self.assertEqual(self.report["baseline_fingerprint"], BASELINE_FINGERPRINT)
        self.assertEqual(self.report["d1_parameters"], 26_114_816)
        self.assertEqual(self.report["d1_blob_sha256"], D1_BLOB_SHA256)
        self.assertEqual(self.report["adapter_blob_sha256"], ADAPTER_BLOB_SHA256)
        self.assertFalse(self.report["training_allowed"])
        self.assertFalse(self.report["recruitment_allowed"])
        self.assertEqual(version("torch"), "2.11.0+cpu")
        self.assertEqual(platform.python_version(), "3.12.10")


if __name__ == "__main__":
    unittest.main()
