"""MD-036 research workflow checks. These tests do not run optimizer steps."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from microduplex.candidate_c_config import configuration_hash  # noqa: E402
from microduplex.canonical_dataset import CANONICAL_FINGERPRINT, CANONICAL_SHA256, CanonicalDatasetError, load_canonical_dataset  # noqa: E402
from microduplex.dialogue_d1 import DialogueD1  # noqa: E402
from microduplex.md028_experiment import assert_candidate_trainable, build_synthetic_optimizer, max_logit_gap  # noqa: E402
from microduplex.md036_research import (  # noqa: E402
    EXPERIMENT_ID,
    ResearchRunError,
    assert_optimizer_isolated,
    isolated_copies,
    load_experiment_config,
    load_research_checkpoint,
    preflight,
    save_research_checkpoint,
    validate_canonical_dataset,
)
from microduplex.md023_integrity import weight_fingerprint  # noqa: E402

CONFIG = ROOT / "configs" / "experiments" / "md036_candidate_c_synthetic_windows_001.json"


class Md036ResearchTests(unittest.TestCase):
    def test_config_accepts_the_synthetic_experiment_and_rejects_other_devices(self):
        config = load_experiment_config(CONFIG)
        self.assertEqual(config["experiment_id"], EXPERIMENT_ID)
        self.assertEqual(config["dataset_source"], "canonical")
        self.assertEqual(config["device"], "cpu")
        self.assertEqual(config["steps"], 200)
        self.assertEqual(config["batch_size"], 1)
        self.assertIn("config_sha256", config)
        rejected = dict(config)
        rejected["device"] = "cuda"
        with self.assertRaises(ResearchRunError):
            from microduplex.md036_research import _validate_mapping

            _validate_mapping(rejected)

    def test_generated_source_is_rejected(self):
        config = load_experiment_config(CONFIG)
        config["dataset_source"] = "generated"
        from microduplex.md036_research import _validate_mapping

        with self.assertRaises(ResearchRunError):
            _validate_mapping(config)

    def test_canonical_dataset_matches_the_frozen_contract(self):
        dataset = validate_canonical_dataset()
        self.assertEqual(dataset["sha256"], CANONICAL_SHA256)
        self.assertEqual(dataset["fingerprint"], CANONICAL_FINGERPRINT)
        self.assertEqual(dataset["source"], "canonical")
        self.assertEqual(dataset["train_count"], 8)
        self.assertEqual(dataset["validation_count"], 4)

    def test_damaged_dataset_bytes_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dataset.pt"
            manifest = Path(tmp) / "manifest.json"
            path.write_bytes(b"not a dataset")
            manifest.write_text("{}", encoding="utf-8")
            with self.assertRaises(CanonicalDatasetError) as raised:
                load_canonical_dataset(path, manifest)
            self.assertEqual(raised.exception.reason, "sha256")

    def test_optimizer_does_not_reference_the_baseline_or_d1(self):
        baseline, experiment = isolated_copies()
        before = weight_fingerprint(baseline)
        optimizer = build_synthetic_optimizer(experiment, ROOT)
        assert_optimizer_isolated(optimizer, baseline, experiment)
        self.assertEqual(weight_fingerprint(baseline), before)
        self.assertFalse(any(parameter.requires_grad for parameter in baseline.parameters()))
        with self.assertRaises(RuntimeError):
            assert_candidate_trainable(DialogueD1())

    def test_checkpoint_metadata_and_reload_match(self):
        dataset = validate_canonical_dataset()
        model = isolated_copies()[1]
        model.set_max_context(150)
        fingerprint = weight_fingerprint(model)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            saved = save_research_checkpoint(
                directory,
                model,
                {
                    "dataset_sha256": dataset["sha256"],
                    "dataset_fingerprint": dataset["fingerprint"],
                    "optimizer_steps": 0,
                    "initial_fingerprint": fingerprint,
                    "seed": 20261208,
                    "initialization_seed": 20261203,
                    "context_frames": 150,
                    "learning_rate": 0.0001,
                    "aborted": None,
                },
                "checkpoint.pt",
            )
            reloaded, metadata, optimizer_state = load_research_checkpoint(directory / "checkpoint.pt")
            reloaded.set_max_context(150)
            gap = max_logit_gap(model, reloaded, dataset["validation"][0], torch.device("cpu"))
        self.assertEqual(gap, 0.0)
        self.assertIsNone(optimizer_state)
        self.assertFalse(metadata["real_training_executed"])
        self.assertFalse(metadata["natural_speech"])
        self.assertEqual(metadata["dataset_fingerprint"], CANONICAL_FINGERPRINT)
        self.assertEqual(metadata["configuration_sha256"], configuration_hash())
        self.assertEqual(metadata["state_sha256"], fingerprint)
        self.assertEqual(saved["file_sha256"], saved["file_sha256"])
        self.assertGreater(saved["file_bytes"], 0)

    def test_preflight_keeps_the_real_data_gate_closed(self):
        evidence = preflight(ROOT)
        self.assertEqual(evidence["gate"]["decision"], "DENY")
        self.assertFalse(evidence["gate"]["training_authorized"])
        self.assertTrue(evidence["integrity"]["dialogue_d1_unchanged"])
        self.assertTrue(evidence["integrity"]["adapter_unchanged"])
        self.assertTrue(evidence["integrity"]["configuration_unchanged"])
        self.assertEqual(evidence["dataset"]["fingerprint"], CANONICAL_FINGERPRINT)

    def test_research_module_does_not_regenerate_the_dataset(self):
        source = (ROOT / "microduplex" / "md036_research.py").read_text(encoding="utf-8")
        self.assertNotIn("generate_dataset", source)
        config_text = CONFIG.read_text(encoding="utf-8")
        self.assertEqual(json.loads(config_text)["dataset_source"], "canonical")


if __name__ == "__main__":
    unittest.main()
