"""Load the MD-029B.5 canonical dataset under PyTorch 2.11. Does not train."""

import hashlib
import json
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.live_pipeline import FROZEN_ENCODEC_SHA256  # noqa: E402
from microduplex.md023_integrity import weight_fingerprint  # noqa: E402
from microduplex.md028_experiment import (  # noqa: E402
    CODEBOOKS,
    CONTEXT_FRAMES,
    PATTERNS,
    VOCAB,
    dataset_fingerprint,
    evaluate_split,
    new_candidate,
    tensor_sha256,
)

DATASET_PATH = ROOT / "artifacts" / "md029b5" / "dataset.pt"
MANIFEST_PATH = ROOT / "artifacts" / "md029b5" / "manifest.json"
EXPECTED_BYTES = 288546
EXPECTED_SHA256 = "f0ffe0e4ffd478fc0aa1b709e2e19f858430141fe0d508c3f4b516275977f216"
HISTORICAL_FINGERPRINT = "9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af"
FORMAT = "md029b5-synthetic-dataset-1"
FIELDS = ("user_tokens", "companion_tokens", "user_activity", "companion_activity", "turn")
STORED_KEYS = {"name", "split", *FIELDS}
DERIVED_KEYS = ("companion_input", "teacher_codes", "language_id")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _with_training_views(example: dict) -> dict:
    """Derive the fields build_example adds. Does not change stored token values."""
    companion = example["companion_tokens"]
    companion_input = torch.zeros_like(companion)
    if companion.shape[0] > 1:
        companion_input[1:] = companion[:-1]
    return {
        **example,
        "companion_input": companion_input,
        "teacher_codes": companion.clone(),
        "language_id": 3,
    }


class CanonicalArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evidence = {
            "dataset_bytes": DATASET_PATH.stat().st_size,
            "dataset_sha256": _sha256(DATASET_PATH),
            "manifest_sha256": _sha256(MANIFEST_PATH),
            "manifest_text": MANIFEST_PATH.read_text(encoding="utf-8"),
        }
        cls.manifest = json.loads(cls.evidence["manifest_text"])
        cls.payload = torch.load(DATASET_PATH, map_location="cpu", weights_only=True)
        cls.examples = cls.payload["examples"]
        cls.fingerprint = dataset_fingerprint(cls.examples)

    @classmethod
    def tearDownClass(cls):
        dataset_sha = _sha256(DATASET_PATH)
        manifest_sha = _sha256(MANIFEST_PATH)
        fingerprint = dataset_fingerprint(cls.examples)
        print(
            "MD029B6_INTEGRITY",
            dataset_sha,
            manifest_sha,
            fingerprint,
            f"dataset_unchanged={dataset_sha == EXPECTED_SHA256}",
            f"manifest_unchanged={manifest_sha == cls.evidence['manifest_sha256']}",
            f"fingerprint_unchanged={fingerprint == HISTORICAL_FINGERPRINT}",
        )
        if dataset_sha != EXPECTED_SHA256 or manifest_sha != cls.evidence["manifest_sha256"]:
            raise AssertionError("artifact bytes changed during verification")

    def test_file_size_and_sha256(self):
        self.assertTrue(DATASET_PATH.is_file())
        self.assertEqual(self.evidence["dataset_bytes"], EXPECTED_BYTES)
        self.assertEqual(self.evidence["dataset_sha256"], EXPECTED_SHA256)
        self.assertEqual(_sha256(DATASET_PATH), EXPECTED_SHA256)

    def test_manifest_identity(self):
        self.assertEqual(self.manifest["format"], FORMAT)
        self.assertEqual(self.manifest["fingerprint"], HISTORICAL_FINGERPRINT)
        self.assertEqual(self.manifest["dataset_sha256"], EXPECTED_SHA256)
        self.assertEqual(self.manifest["dataset_bytes"], EXPECTED_BYTES)
        self.assertEqual(self.manifest["encodec_sha256"], FROZEN_ENCODEC_SHA256)
        self.assertEqual(self.manifest["torch"], "2.2.2+cpu")

    def test_safe_load_and_fingerprint(self):
        self.assertEqual(torch.__version__, "2.11.0+cpu")
        self.assertFalse(torch.cuda.is_available())
        self.assertEqual(self.payload["format"], FORMAT)
        self.assertEqual(self.payload["fingerprint"], HISTORICAL_FINGERPRINT)
        self.assertEqual(self.fingerprint, HISTORICAL_FINGERPRINT)
        self.assertEqual(len(self.examples), 12)

    def test_examples_match_pattern_order(self):
        names = [example["name"] for example in self.examples]
        splits = [example["split"] for example in self.examples]
        self.assertEqual(names, [spec["name"] for spec in PATTERNS])
        self.assertEqual(splits, [spec["split"] for spec in PATTERNS])
        self.assertEqual(splits.count("train"), 8)
        self.assertEqual(splits.count("validation"), 4)
        for example, component in zip(self.examples, self.manifest["components"]):
            self.assertEqual(example["name"], component["name"])
            self.assertEqual(example["split"], component["split"])
            self.assertEqual(set(example), STORED_KEYS)
            for key in FIELDS:
                tensor = example[key]
                self.assertEqual(tuple(tensor.shape), (CONTEXT_FRAMES, CODEBOOKS) if key.endswith("tokens") else (CONTEXT_FRAMES,))
                self.assertEqual(tensor.dtype, torch.int64)
                self.assertEqual(tensor_sha256(tensor), component["hashes"][key])
            self.assertGreaterEqual(int(example["user_tokens"].min()), 0)
            self.assertLess(int(example["user_tokens"].max()), VOCAB)
            self.assertGreaterEqual(int(example["companion_tokens"].min()), 0)
            self.assertLess(int(example["companion_tokens"].max()), VOCAB)
            self.assertTrue(set(int(value) for value in example["user_activity"].unique().tolist()) <= {0, 1})
            self.assertTrue(set(int(value) for value in example["companion_activity"].unique().tolist()) <= {0, 1})
            self.assertTrue(set(int(value) for value in example["turn"].unique().tolist()) <= {0, 1, 2, 3})

    def test_training_interface_needs_derived_fields(self):
        for example in self.examples:
            for key in DERIVED_KEYS:
                self.assertNotIn(key, example)

    def test_eval_only_loss_is_finite_and_weights_stay_put(self):
        before_tokens = dataset_fingerprint(self.examples)
        model = new_candidate()
        before_weights = weight_fingerprint(model)
        prepared = [_with_training_views(example) for example in self.examples]
        for original, viewed in zip(self.examples, prepared):
            self.assertTrue(torch.equal(viewed["teacher_codes"], original["companion_tokens"]))
            self.assertTrue(torch.equal(viewed["companion_input"][1:], original["companion_tokens"][:-1]))
            self.assertTrue(torch.equal(viewed["companion_input"][:1], torch.zeros_like(original["companion_tokens"][:1])))
            self.assertEqual(viewed["language_id"], 3)
        train = [item for item in prepared if item["split"] == "train"]
        validation = [item for item in prepared if item["split"] == "validation"]
        device = torch.device("cpu")
        train_report = evaluate_split(model, train, device)
        val_report = evaluate_split(model, validation, device)
        self.assertTrue(train_report["finite"])
        self.assertTrue(val_report["finite"])
        self.assertEqual(train_report["examples"], 8)
        self.assertEqual(val_report["examples"], 4)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertEqual(weight_fingerprint(model), before_weights)
        self.assertFalse(model.training)
        self.assertEqual(dataset_fingerprint(self.examples), before_tokens)
        print(
            "MD029B6_EVAL",
            f"train_loss={train_report['loss']}",
            f"train_finite={train_report['finite']}",
            f"val_loss={val_report['loss']}",
            f"val_finite={val_report['finite']}",
            f"weights_unchanged={weight_fingerprint(model) == before_weights}",
        )

    def test_artifact_bytes_survive_verification(self):
        self.assertEqual(_sha256(DATASET_PATH), EXPECTED_SHA256)
        self.assertEqual(_sha256(MANIFEST_PATH), self.evidence["manifest_sha256"])
        self.assertEqual(MANIFEST_PATH.read_text(encoding="utf-8"), self.evidence["manifest_text"])
        self.assertEqual(dataset_fingerprint(self.examples), HISTORICAL_FINGERPRINT)


if __name__ == "__main__":
    unittest.main()
