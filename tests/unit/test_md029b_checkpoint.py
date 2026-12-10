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

from microduplex.canonical_source import CanonicalSourceError, canonical_blob_sha256  # noqa: E402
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
HISTORICAL_BASELINE_FINGERPRINT = "91de50bc32501a930bc60c7b5c8a644005c906d23e58724c363cbbc5c2fd5cd9"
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


def _git_blob_sha256(relative: str, root: Path | None = None) -> str:
    """SHA-256 of the canonical blob. A working-tree edit fails closed."""
    return canonical_blob_sha256(ROOT if root is None else root, relative)


def _file_identity(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _deltas(measured: dict, reported: dict) -> dict:
    return {
        "loss": measured["loss"] - reported["loss"],
        "token_accuracy": measured["token_accuracy"] - reported["token_accuracy"],
        "terms": {name: measured["terms"][name] - reported["terms"][name] for name in reported["terms"]},
    }


def _clone_state(model: torch.nn.Module) -> dict:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


class CheckpointValidationTests(unittest.TestCase):
    evidence: dict = {}
    stage_errors: dict = {}

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.evidence = {}
        cls.stage_errors = {}

        def stage(name, func):
            try:
                cls.evidence[name] = func()
            except Exception as exc:
                cls.stage_errors[name] = f"{type(exc).__name__}: {exc}"

        def checkpoint_before():
            path = experiment_path(ROOT, "checkpoint.pt")
            return {"path": path, "identity": _file_identity(path)}

        def encodec_before():
            path = require_frozen_encodec_checkpoint()
            return {"path": path, "identity": _file_identity(path)}

        def baseline_before():
            model = new_candidate()
            return {
                "model": model,
                "fingerprint": weight_fingerprint(model),
                "state": _clone_state(model),
                "parameters": model.parameter_count(),
            }

        def d1_before():
            model = DialogueD1()
            model.reset_deterministic(INIT_SEED)
            parameters = sum(parameter.numel() for parameter in model.parameters())
            return {
                "model": model,
                "fingerprint": weight_fingerprint(model),
                "state": _clone_state(model),
                "parameters": parameters,
            }

        def loaded():
            if "checkpoint_before" not in cls.evidence:
                raise RuntimeError(cls.stage_errors.get("checkpoint_before", "checkpoint identity missing"))
            model, payload = load_experiment(ROOT)
            return {"model": model, "payload": payload, "fingerprint": weight_fingerprint(model)}

        def dataset():
            if "encodec_before" not in cls.evidence:
                raise RuntimeError(cls.stage_errors.get("encodec_before", "encodec identity missing"))
            codec = load_frozen_codec()
            return generate_dataset(codec, CONTEXT_FRAMES)

        def evaluation():
            if "loaded" not in cls.evidence or "dataset" not in cls.evidence:
                missing = "loaded" if "loaded" not in cls.evidence else "dataset"
                raise RuntimeError(cls.stage_errors.get(missing, f"{missing} missing"))
            model = cls.evidence["loaded"]["model"]
            data = cls.evidence["dataset"]
            model.set_max_context(CONTEXT_FRAMES)
            device = torch.device("cpu")
            train = evaluate_split(model, data["train"], device)
            validation = evaluate_split(model, data["validation"], device)
            return {"train": train, "validation": validation, "training": model.training, "device": device}

        def repeated():
            if "evaluation" not in cls.evidence:
                raise RuntimeError(cls.stage_errors.get("evaluation", "evaluation missing"))
            model = cls.evidence["loaded"]["model"]
            example = cls.evidence["dataset"]["train"][0]
            device = cls.evidence["evaluation"]["device"]
            with torch.no_grad():
                first = forward_loss(model, example, device)["output"]["code_logits"]
                second = forward_loss(model, example, device)["output"]["code_logits"]
            return {
                "name": example["name"],
                "logit_gap": float((first - second).abs().max().item()),
                "training": model.training,
            }

        def after():
            path = cls.evidence["checkpoint_before"]["path"]
            encodec = require_frozen_encodec_checkpoint()
            baseline = cls.evidence["baseline_before"]
            frozen = cls.evidence["d1_before"]
            status = project_status()
            return {
                "checkpoint": _file_identity(path),
                "encodec_path": encodec,
                "encodec": _file_identity(encodec),
                "baseline_fingerprint": weight_fingerprint(baseline["model"]),
                "baseline_delta": parameter_delta(baseline["state"], baseline["model"]),
                "d1_fingerprint": weight_fingerprint(frozen["model"]),
                "d1_delta": parameter_delta(frozen["state"], frozen["model"]),
                "trained_fingerprint": weight_fingerprint(cls.evidence["loaded"]["model"]),
                "status": status,
                "d1_blob_sha256": _git_blob_sha256("microduplex/dialogue_d1.py"),
                "adapter_blob_sha256": _git_blob_sha256("microduplex/encodec_stream.py"),
            }

        stage("checkpoint_before", checkpoint_before)
        stage("encodec_before", encodec_before)
        stage("baseline_before", baseline_before)
        stage("d1_before", d1_before)
        stage("loaded", loaded)
        stage("dataset", dataset)
        stage("evaluation", evaluation)
        stage("repeated", repeated)
        stage("after", after)
        cls._print_report()

    @classmethod
    def _print_report(cls):
        loaded = cls.evidence.get("loaded")
        dataset = cls.evidence.get("dataset")
        evaluation = cls.evidence.get("evaluation")
        repeated = cls.evidence.get("repeated")
        baseline = cls.evidence.get("baseline_before")
        after = cls.evidence.get("after")
        print("MD029B_STAGES", cls.stage_errors or "ok")
        print(
            "MD029B_ENV",
            platform.platform(),
            platform.python_version(),
            version("torch"),
            version("torchaudio"),
            version("encodec"),
            version("numpy"),
            f"threads={torch.get_num_threads()}",
            f"cuda={torch.cuda.is_available()}",
        )
        if baseline is not None:
            print("MD029B_WINDOWS_BASELINE", baseline["fingerprint"], baseline["parameters"])
        if loaded is not None:
            payload = loaded["payload"]
            print(
                "MD029B_PROVENANCE",
                f"historical_baseline={payload.get('baseline_fingerprint')}",
                f"trained={loaded['fingerprint']}",
                f"stored_dataset={payload.get('dataset_fingerprint')}",
            )
        if dataset is not None:
            print(
                "MD029B_DATASET",
                dataset["fingerprint"],
                dataset["example_count"],
                dataset["train_count"],
                dataset["validation_count"],
            )
        if evaluation is not None:
            train = evaluation["train"]
            validation = evaluation["validation"]
            print("MD029B_TRAIN", train["loss"], train["token_accuracy"], train["finite"], train["terms"])
            print("MD029B_VALIDATION", validation["loss"], validation["token_accuracy"], validation["finite"], validation["terms"])
            print("MD029B_DELTAS", _deltas(train, REPORTED["train"]), _deltas(validation, REPORTED["validation"]))
            print("MD029B_EVAL_MODE", evaluation["training"])
        if repeated is not None:
            print("MD029B_LOGIT_GAP", repeated["name"], repeated["logit_gap"], repeated["training"])
        if after is not None and loaded is not None and baseline is not None:
            try:
                distance = parameter_delta(baseline["state"], loaded["model"])
            except Exception as exc:
                distance = f"{type(exc).__name__}: {exc}"
            print("MD029B_DISTANCE", distance)
            print(
                "MD029B_AFTER",
                after["checkpoint"],
                after["encodec"],
                after["baseline_fingerprint"],
                after["d1_fingerprint"],
                after["status"]["training_allowed"],
                after["status"]["recruitment_allowed"],
            )

    def _require_stage(self, name: str):
        if name in self.stage_errors:
            self.fail(f"{name}: {self.stage_errors[name]}")
        self.assertIn(name, self.evidence, f"{name} produced no evidence")

    def test_checkpoint_integrity_and_loading(self):
        self._require_stage("checkpoint_before")
        self._require_stage("loaded")
        identity = self.evidence["checkpoint_before"]["identity"]
        loaded = self.evidence["loaded"]
        payload = loaded["payload"]
        self.assertEqual(identity["bytes"], CHECKPOINT_BYTES)
        self.assertEqual(identity["sha256"], CHECKPOINT_SHA256)
        self.assertEqual(payload.get("format"), "md028-synthetic-experiment-1")
        self.assertIs(payload.get("synthetic"), True)
        self.assertIs(payload.get("real_data"), False)
        self.assertIs(payload.get("real_training_executed"), False)
        self.assertIs(payload.get("natural_speech"), False)
        self.assertIs(payload.get("language_competence"), False)
        self.assertEqual(payload.get("architecture"), "c_compact")
        self.assertEqual(payload.get("configuration_sha256"), CONFIGURATION_SHA256)
        self.assertEqual(configuration_hash(), CONFIGURATION_SHA256)
        self.assertEqual(payload.get("state_sha256"), TRAINED_FINGERPRINT)
        self.assertEqual(loaded["model"].parameter_count(), 3_982_720)
        self.assertEqual(loaded["model"].shape.name, "c_compact")
        self.assertEqual(loaded["fingerprint"], TRAINED_FINGERPRINT)

    def test_historical_metadata_provenance(self):
        self._require_stage("loaded")
        payload = self.evidence["loaded"]["payload"]
        self.assertEqual(payload.get("baseline_fingerprint"), HISTORICAL_BASELINE_FINGERPRINT)
        self.assertEqual(payload.get("dataset_fingerprint"), DATASET_FINGERPRINT)

    def test_current_machine_baseline_immutability(self):
        self._require_stage("baseline_before")
        self._require_stage("loaded")
        self._require_stage("after")
        before = self.evidence["baseline_before"]
        after = self.evidence["after"]
        self.assertEqual(before["parameters"], 3_982_720)
        self.assertEqual(after["baseline_fingerprint"], before["fingerprint"])
        self.assertEqual(after["baseline_delta"], 0.0)
        self.assertNotEqual(before["fingerprint"], self.evidence["loaded"]["fingerprint"])

    def test_dataset_regeneration(self):
        self._require_stage("dataset")
        dataset = self.evidence["dataset"]
        self.assertEqual(dataset["fingerprint"], DATASET_FINGERPRINT)
        self.assertEqual(dataset["example_count"], 12)
        self.assertEqual(dataset["train_count"], 8)
        self.assertEqual(dataset["validation_count"], 4)

    def test_train_evaluation(self):
        self._require_stage("evaluation")
        train = self.evidence["evaluation"]["train"]
        self.assertTrue(train["finite"])
        self.assertEqual(train["examples"], 8)
        self.assertTrue(torch.isfinite(torch.tensor(train["loss"])))
        self.assertTrue(torch.isfinite(torch.tensor(train["token_accuracy"])))
        for value in train["terms"].values():
            self.assertTrue(torch.isfinite(torch.tensor(value)))
        self.assertIs(self.evidence["evaluation"]["training"], False)

    def test_validation_evaluation(self):
        self._require_stage("evaluation")
        validation = self.evidence["evaluation"]["validation"]
        self.assertTrue(validation["finite"])
        self.assertEqual(validation["examples"], 4)
        self.assertTrue(torch.isfinite(torch.tensor(validation["loss"])))
        self.assertTrue(torch.isfinite(torch.tensor(validation["token_accuracy"])))
        for value in validation["terms"].values():
            self.assertTrue(torch.isfinite(torch.tensor(value)))

    def test_deterministic_inference(self):
        self._require_stage("repeated")
        repeated = self.evidence["repeated"]
        self.assertEqual(repeated["name"], "both_silence")
        self.assertLessEqual(repeated["logit_gap"], LOGIT_TOLERANCE)
        self.assertIs(repeated["training"], False)
        self._require_stage("after")
        self.assertEqual(self.evidence["after"]["trained_fingerprint"], TRAINED_FINGERPRINT)

    def test_frozen_assets_and_governance(self):
        self._require_stage("encodec_before")
        self._require_stage("d1_before")
        self._require_stage("after")
        before = self.evidence["encodec_before"]["identity"]
        after = self.evidence["after"]
        frozen = self.evidence["d1_before"]
        self.assertEqual(before["bytes"], FROZEN_ENCODEC_BYTES)
        self.assertEqual(before["sha256"], FROZEN_ENCODEC_SHA256)
        self.assertEqual(after["encodec"], before)
        self.assertEqual(after["checkpoint"], self.evidence["checkpoint_before"]["identity"])
        self.assertEqual(frozen["parameters"], 26_114_816)
        self.assertEqual(after["d1_fingerprint"], frozen["fingerprint"])
        self.assertEqual(after["d1_delta"], 0.0)
        self.assertEqual(after["d1_blob_sha256"], D1_BLOB_SHA256)
        self.assertEqual(after["adapter_blob_sha256"], ADAPTER_BLOB_SHA256)
        self.assertIs(after["status"]["training_allowed"], False)
        self.assertIs(after["status"]["recruitment_allowed"], False)


class Md029bSourceIntegrityTests(unittest.TestCase):
    """Working-tree checks for the MD-029B blob helper. No model and no training."""

    def test_crlf_checkout_matches_canonical_blob(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            env = os.environ.copy()
            env.update(
                {
                    "GIT_AUTHOR_NAME": "md035",
                    "GIT_AUTHOR_EMAIL": "md035@example.com",
                    "GIT_COMMITTER_NAME": "md035",
                    "GIT_COMMITTER_EMAIL": "md035@example.com",
                }
            )

            def git(*args: str) -> None:
                completed = subprocess_run(args, repo, env)
                self.assertEqual(completed.returncode, 0, completed.stderr.decode("utf-8", errors="replace"))

            git("init", "-b", "main")
            git("config", "core.autocrlf", "true")
            relative = "sample.py"
            (repo / relative).write_bytes(b"alpha\nbeta\n")
            git("add", "--", relative)
            git("commit", "-m", "lf")
            (repo / relative).write_bytes(b"alpha\r\nbeta\r\n")
            digest = _git_blob_sha256(relative, repo)
            self.assertEqual(digest, hashlib.sha256(b"alpha\nbeta\n").hexdigest())

    def test_uncommitted_edit_fails(self):
        import os
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            env = os.environ.copy()
            env.update(
                {
                    "GIT_AUTHOR_NAME": "md035",
                    "GIT_AUTHOR_EMAIL": "md035@example.com",
                    "GIT_COMMITTER_NAME": "md035",
                    "GIT_COMMITTER_EMAIL": "md035@example.com",
                }
            )

            def git(*args: str) -> None:
                completed = subprocess_run(args, repo, env)
                self.assertEqual(completed.returncode, 0, completed.stderr.decode("utf-8", errors="replace"))

            git("init", "-b", "main")
            (repo / "sample.py").write_bytes(b"alpha\n")
            git("add", "--", "sample.py")
            git("commit", "-m", "base")
            (repo / "sample.py").write_bytes(b"alpha\nedited\n")
            with self.assertRaises(CanonicalSourceError) as raised:
                _git_blob_sha256("sample.py", repo)
            self.assertIn("differs from committed blob", str(raised.exception))

    def test_missing_git_fails_closed(self):
        from unittest.mock import patch

        with patch("microduplex.canonical_source.subprocess.run", side_effect=FileNotFoundError("git")):
            with self.assertRaises(CanonicalSourceError) as raised:
                _git_blob_sha256("microduplex/dialogue_d1.py")
        self.assertIn("git unavailable", str(raised.exception).lower())

    def test_missing_source_fails_closed(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(CanonicalSourceError) as raised:
                _git_blob_sha256("missing.py", Path(tmp))
        self.assertIn("missing frozen source: missing.py", str(raised.exception))

    def test_committed_project_sources_keep_frozen_hashes(self):
        self.assertEqual(_git_blob_sha256("microduplex/dialogue_d1.py"), D1_BLOB_SHA256)
        self.assertEqual(_git_blob_sha256("microduplex/encodec_stream.py"), ADAPTER_BLOB_SHA256)


def subprocess_run(args, repo, env):
    return subprocess.run(["git", *args], cwd=repo, env=env, capture_output=True, check=False)


if __name__ == "__main__":
    unittest.main()
