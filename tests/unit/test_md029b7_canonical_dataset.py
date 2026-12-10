"""Canonical dataset adapter. Does not train."""

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.canonical_dataset import (  # noqa: E402
    CANONICAL_DATASET,
    CANONICAL_FINGERPRINT,
    CANONICAL_FORMAT,
    CANONICAL_MANIFEST,
    CANONICAL_SHA256,
    FROZEN_CONTRACT,
    CanonicalContract,
    CanonicalDatasetError,
    load_canonical_dataset,
    load_training_source,
    prepare_example,
)
from microduplex.candidate_c_config import LANGUAGE_IDS  # noqa: E402
from microduplex.md023_integrity import weight_fingerprint  # noqa: E402
from microduplex.md028_experiment import (  # noqa: E402
    PATTERNS,
    dataset_fingerprint,
    evaluate_split,
    new_candidate,
    training_fields,
)

EXPECTED_ENCODEC = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CanonicalAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sha_before = _sha256(CANONICAL_DATASET)
        cls.manifest_before = _sha256(CANONICAL_MANIFEST)
        cls.dataset = load_training_source("canonical")

    @classmethod
    def tearDownClass(cls):
        sha_after = _sha256(CANONICAL_DATASET)
        manifest_after = _sha256(CANONICAL_MANIFEST)
        fingerprint = dataset_fingerprint(cls.dataset["examples"])
        print(
            "MD029B7_INTEGRITY",
            f"sha_before={cls.sha_before}",
            f"sha_after={sha_after}",
            f"manifest_before={cls.manifest_before}",
            f"manifest_after={manifest_after}",
            f"fingerprint={fingerprint}",
            f"train={cls.dataset['train_count']}",
            f"validation={cls.dataset['validation_count']}",
        )
        if sha_after != CANONICAL_SHA256 or manifest_after != cls.manifest_before or fingerprint != CANONICAL_FINGERPRINT:
            raise AssertionError("canonical artifact changed during adapter tests")

    def test_environment_and_frozen_contract(self):
        self.assertEqual(torch.__version__, "2.11.0+cpu")
        self.assertFalse(torch.cuda.is_available())
        self.assertEqual(self.sha_before, CANONICAL_SHA256)
        self.assertEqual(CANONICAL_DATASET.stat().st_size, 288546)
        self.assertEqual(FROZEN_CONTRACT.encodec_sha256, EXPECTED_ENCODEC)
        self.assertEqual(LANGUAGE_IDS["unspecified"], 3)

    def test_valid_canonical_load(self):
        self.assertEqual(self.dataset["source"], "canonical")
        self.assertEqual(self.dataset["format"], CANONICAL_FORMAT)
        self.assertEqual(self.dataset["fingerprint"], CANONICAL_FINGERPRINT)
        self.assertEqual(self.dataset["sha256"], CANONICAL_SHA256)
        self.assertEqual(self.dataset["example_count"], 12)
        self.assertEqual([example["name"] for example in self.dataset["examples"]], [spec["name"] for spec in PATTERNS])

    def test_splits_are_deterministic(self):
        again = load_canonical_dataset()
        self.assertEqual(self.dataset["train_count"], 8)
        self.assertEqual(self.dataset["validation_count"], 4)
        self.assertEqual([item["name"] for item in self.dataset["train"]], [item["name"] for item in again["train"]])
        self.assertEqual([item["name"] for item in self.dataset["validation"]], [item["name"] for item in again["validation"]])
        self.assertEqual({item["split"] for item in self.dataset["train"]}, {"train"})
        self.assertEqual({item["split"] for item in self.dataset["validation"]}, {"validation"})
        self.assertTrue(set(item["name"] for item in self.dataset["train"]).isdisjoint(item["name"] for item in self.dataset["validation"]))

    def test_parity_with_build_example_fields(self):
        raw = torch.load(CANONICAL_DATASET, map_location="cpu", weights_only=True)
        self.assertEqual(len(self.dataset["examples"]), 12)
        for stored, prepared in zip(raw["examples"], self.dataset["examples"]):
            fields = training_fields(stored["companion_tokens"])
            shifted = torch.zeros_like(stored["companion_tokens"])
            shifted[1:] = stored["companion_tokens"][:-1]
            self.assertTrue(torch.equal(prepared["companion_input"], fields["companion_input"]))
            self.assertTrue(torch.equal(prepared["companion_input"], shifted))
            self.assertTrue(torch.equal(prepared["companion_input"][:1], torch.zeros_like(stored["companion_tokens"][:1])))
            self.assertTrue(torch.equal(prepared["teacher_codes"], stored["companion_tokens"]))
            self.assertTrue(torch.equal(prepared["teacher_codes"], fields["teacher_codes"]))
            self.assertEqual(prepared["language_id"], fields["language_id"])
            self.assertEqual(prepared["language_id"], LANGUAGE_IDS["unspecified"])
            for key in ("user_tokens", "companion_tokens", "user_activity", "companion_activity", "turn"):
                self.assertTrue(torch.equal(prepared[key], stored[key]))
        direct = prepare_example(raw["examples"][0])
        for key in ("user_tokens", "companion_tokens", "user_activity", "companion_activity", "turn"):
            self.assertEqual(direct[key].data_ptr(), raw["examples"][0][key].data_ptr())
        self.assertEqual(dataset_fingerprint(self.dataset["examples"]), CANONICAL_FINGERPRINT)

    def test_safe_load_uses_weights_only(self):
        with patch("microduplex.canonical_dataset.torch.load", wraps=torch.load) as loaded:
            load_canonical_dataset()
        self.assertEqual(loaded.call_args.kwargs["map_location"], "cpu")
        self.assertTrue(loaded.call_args.kwargs["weights_only"])

    def test_canonical_source_does_not_generate(self):
        with patch("microduplex.canonical_dataset.generate_dataset") as generated:
            loaded = load_training_source("canonical")
        generated.assert_not_called()
        self.assertEqual(loaded["fingerprint"], CANONICAL_FINGERPRINT)

    def test_generated_source_is_explicit(self):
        sentinel = {"examples": [], "train": [], "validation": [], "fingerprint": "generated"}
        with patch("microduplex.canonical_dataset.generate_dataset", return_value=sentinel) as generated:
            loaded = load_training_source("generated", codec=object())
        generated.assert_called_once()
        self.assertEqual(loaded["source"], "generated")
        with patch("microduplex.canonical_dataset.generate_dataset") as generated:
            with self.assertRaises(CanonicalDatasetError) as missing_codec:
                load_training_source("generated")
            with self.assertRaises(CanonicalDatasetError) as unknown:
                load_training_source("canonical-or-generated")
        generated.assert_not_called()
        self.assertEqual(missing_codec.exception.reason, "codec_required")
        self.assertEqual(unknown.exception.reason, "source")

    def test_eval_only_loss_keeps_weights_and_artifact(self):
        model = new_candidate()
        before = weight_fingerprint(model)
        device = torch.device("cpu")
        train_report = evaluate_split(model, self.dataset["train"], device)
        validation_report = evaluate_split(model, self.dataset["validation"], device)
        after = weight_fingerprint(model)
        self.assertTrue(train_report["finite"])
        self.assertTrue(validation_report["finite"])
        self.assertEqual((train_report["examples"], validation_report["examples"]), (8, 4))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertEqual(after, before)
        self.assertFalse(model.training)
        self.assertEqual(_sha256(CANONICAL_DATASET), CANONICAL_SHA256)
        self.assertEqual(dataset_fingerprint(self.dataset["examples"]), CANONICAL_FINGERPRINT)
        print(
            "MD029B7_EVAL",
            f"train_loss={train_report['loss']}",
            f"train_finite={train_report['finite']}",
            f"val_loss={validation_report['loss']}",
            f"val_finite={validation_report['finite']}",
            f"weights_before={before}",
            f"weights_after={after}",
            f"grads_absent={all(parameter.grad is None for parameter in model.parameters())}",
        )


class CanonicalRejectionTests(unittest.TestCase):
    def test_missing_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "absent.pt"
            with self.assertRaises(CanonicalDatasetError) as raised:
                load_canonical_dataset(missing, CANONICAL_MANIFEST)
        self.assertEqual(raised.exception.reason, "missing")

    def test_incorrect_sha256_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            copied = Path(tmp) / "dataset.pt"
            shutil.copyfile(CANONICAL_DATASET, copied)
            blob = bytearray(copied.read_bytes())
            blob[-1] ^= 0xFF
            copied.write_bytes(blob)
            with self.assertRaises(CanonicalDatasetError) as raised:
                load_canonical_dataset(copied, CANONICAL_MANIFEST, FROZEN_CONTRACT)
        self.assertEqual(raised.exception.reason, "sha256")
        self.assertEqual(_sha256(CANONICAL_DATASET), CANONICAL_SHA256)

    def test_incorrect_fingerprint_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, manifest_path, contract = self._fixture(Path(tmp), self._wrong_fingerprint)
            with self.assertRaises(CanonicalDatasetError) as raised:
                load_canonical_dataset(path, manifest_path, contract)
        self.assertEqual(raised.exception.reason, "fingerprint")

    def test_invalid_format_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, manifest_path, contract = self._fixture(Path(tmp), self._wrong_format)
            with self.assertRaises(CanonicalDatasetError) as raised:
                load_canonical_dataset(path, manifest_path, contract)
        self.assertEqual(raised.exception.reason, "format")

    def test_invalid_shape_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, manifest_path, contract = self._fixture(Path(tmp), self._short_tokens)
            with self.assertRaises(CanonicalDatasetError) as raised:
                load_canonical_dataset(path, manifest_path, contract)
        self.assertEqual(raised.exception.reason, "shape")

    def test_invalid_token_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, manifest_path, contract = self._fixture(Path(tmp), self._token_above_vocab)
            with self.assertRaises(CanonicalDatasetError) as raised:
                load_canonical_dataset(path, manifest_path, contract)
        self.assertEqual(raised.exception.reason, "token_range")

    def test_invalid_split_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, manifest_path, contract = self._fixture(Path(tmp), self._holdout_split)
            with self.assertRaises(CanonicalDatasetError) as raised:
                load_canonical_dataset(path, manifest_path, contract)
        self.assertEqual(raised.exception.reason, "split")

    def test_component_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "manifest.json"
            manifest = json.loads(CANONICAL_MANIFEST.read_text(encoding="utf-8"))
            manifest["components"][0]["hashes"]["user_tokens"] = "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(CanonicalDatasetError) as raised:
                load_canonical_dataset(CANONICAL_DATASET, manifest_path, FROZEN_CONTRACT)
        self.assertEqual(raised.exception.reason, "component_hash")
        self.assertEqual(_sha256(CANONICAL_DATASET), CANONICAL_SHA256)

    @staticmethod
    def _fixture(tmp: Path, mutate) -> tuple[Path, Path, CanonicalContract]:
        payload = torch.load(CANONICAL_DATASET, map_location="cpu", weights_only=True)
        manifest = json.loads(CANONICAL_MANIFEST.read_text(encoding="utf-8"))
        mutate(payload, manifest)
        path = tmp / "dataset.pt"
        manifest_path = tmp / "manifest.json"
        torch.save(payload, path)
        blob = path.read_bytes()
        manifest["dataset_sha256"] = hashlib.sha256(blob).hexdigest()
        manifest["dataset_bytes"] = len(blob)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        contract = CanonicalContract(
            nbytes=len(blob),
            sha256=manifest["dataset_sha256"],
            fingerprint=manifest["fingerprint"],
            format=CANONICAL_FORMAT,
            encodec_sha256=FROZEN_CONTRACT.encodec_sha256,
        )
        return path, manifest_path, contract

    @staticmethod
    def _retarget_fingerprint(payload, manifest):
        fingerprint = dataset_fingerprint(payload["examples"])
        payload["fingerprint"] = fingerprint
        manifest["fingerprint"] = fingerprint

    @staticmethod
    def _wrong_fingerprint(payload, manifest):
        payload["fingerprint"] = "0" * 64
        manifest["fingerprint"] = CANONICAL_FINGERPRINT

    @staticmethod
    def _wrong_format(payload, manifest):
        payload["format"] = "not-the-canonical-format"
        manifest["format"] = CANONICAL_FORMAT

    @classmethod
    def _short_tokens(cls, payload, manifest):
        payload["examples"][0]["user_tokens"] = payload["examples"][0]["user_tokens"][:149].contiguous()
        cls._retarget_fingerprint(payload, manifest)

    @classmethod
    def _token_above_vocab(cls, payload, manifest):
        tokens = payload["examples"][0]["user_tokens"].clone()
        tokens[0, 0] = 1024
        payload["examples"][0]["user_tokens"] = tokens
        cls._retarget_fingerprint(payload, manifest)

    @classmethod
    def _holdout_split(cls, payload, manifest):
        payload["examples"][0]["split"] = "holdout"
        cls._retarget_fingerprint(payload, manifest)


if __name__ == "__main__":
    unittest.main()
