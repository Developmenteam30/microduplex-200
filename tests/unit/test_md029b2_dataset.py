"""Component fingerprints for the synthetic MD-028 dataset. Does not train."""

import hashlib
import json
import os
import platform
import sys
import unittest
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.live_pipeline import load_frozen_codec  # noqa: E402
from microduplex.md028_experiment import (  # noqa: E402
    CONTEXT_FRAMES,
    PATTERNS,
    dataset_fingerprint,
    encode_waveform,
    experiment_path,
    generate_dataset,
    render_pattern,
    tensor_sha256,
)

FIELDS = ("user_tokens", "companion_tokens", "user_activity", "companion_activity", "turn")
HISTORICAL_FINGERPRINT = "9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af"
WINDOWS_FOUR_THREAD_FINGERPRINT = "9f57709be22d31a2aa6b6de2f6bcf9e0b77ccf34d2eb189f0655cfc6b316edf2"
LABEL_FIELDS = ("user_activity", "companion_activity", "turn")
TOKEN_FIELDS = ("user_tokens", "companion_tokens")
SAVED_LABEL_COUNTS = {
    "user_activity": {"0": 825, "1": 975},
    "companion_activity": {"0": 850, "1": 950},
    "turn": {"0": 250, "1": 375, "2": 575, "3": 600},
}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _integer_labels(spec: dict, frames: int) -> dict[str, np.ndarray]:
    user = np.zeros(frames, dtype=np.int64)
    companion = np.zeros(frames, dtype=np.int64)
    for start, end, _frequency, _amplitude in spec["user"]:
        user[max(0, start) : min(frames, end)] = 1
    for start, end, _frequency, _amplitude in spec["companion"]:
        companion[max(0, start) : min(frames, end)] = 1
    turn = np.zeros(frames, dtype=np.int64)
    both = (user == 1) & (companion == 1)
    user_only = (user == 1) & (companion == 0)
    companion_only = (user == 0) & (companion == 1)
    turn[both] = 1
    turn[companion_only] = 2
    turn[user_only] = 3
    return {"user_activity": user, "companion_activity": companion, "turn": turn}


def _token_summary(tokens: torch.Tensor) -> dict:
    codes = tokens.detach().cpu().to(dtype=torch.long)
    flat = codes.reshape(-1)
    histogram = torch.bincount(flat, minlength=1024)
    columns = []
    for index in range(codes.shape[-1]):
        column = codes[:, index]
        columns.append(
            {
                "codebook": index,
                "minimum": int(column.min()),
                "maximum": int(column.max()),
                "unique": int(torch.unique(column).numel()),
            }
        )
    return {
        "shape": tuple(int(item) for item in codes.shape),
        "minimum": int(codes.min()),
        "maximum": int(codes.max()),
        "unique": int(torch.unique(codes).numel()),
        "histogram_sha256": tensor_sha256(histogram),
        "codebooks": columns,
    }


def _label_summary(labels: torch.Tensor) -> dict:
    values = labels.detach().cpu().to(dtype=torch.long).reshape(-1)
    keys = sorted(int(item) for item in torch.unique(values).tolist())
    return {
        "shape": tuple(int(item) for item in labels.shape),
        "counts": {str(key): int((values == key).sum()) for key in keys},
    }


class DatasetDiagnosticTests(unittest.TestCase):
    evidence: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.saved_threads = torch.get_num_threads()
        try:
            cls.evidence = cls._collect()
        finally:
            torch.set_num_threads(cls.saved_threads)
        cls._print_report()

    @classmethod
    def _run(cls, codec, count: int) -> dict:
        torch.set_num_threads(count)
        dataset = generate_dataset(codec, CONTEXT_FRAMES)
        return {
            "observed_threads": torch.get_num_threads(),
            "fingerprint": dataset["fingerprint"],
            "examples": dataset["examples"],
            "label_distribution": dataset["label_distribution"],
            "hashes": {field: [tensor_sha256(item[field]) for item in dataset["examples"]] for field in FIELDS},
        }

    @classmethod
    def _encode(cls, codec, count: int, samples: np.ndarray) -> torch.Tensor:
        torch.set_num_threads(count)
        return encode_waveform(codec, np.ascontiguousarray(samples, dtype=np.float32))

    @classmethod
    def _collect(cls) -> dict:
        codec = load_frozen_codec()
        rendered = [render_pattern(spec, CONTEXT_FRAMES) for spec in PATTERNS]
        rendered_again = [render_pattern(spec, CONTEXT_FRAMES) for spec in PATTERNS]
        silence = np.array(rendered[0]["user_wave"], copy=True)
        tone = np.array(rendered[1]["user_wave"], copy=True)
        runs = {1: [cls._run(codec, 1), cls._run(codec, 1)], 2: [cls._run(codec, 2)], 4: [cls._run(codec, 4), cls._run(codec, 4)]}
        silence_1 = cls._encode(codec, 1, silence)
        silence_1b = cls._encode(codec, 1, silence)
        silence_4 = cls._encode(codec, 4, silence)
        tone_1 = cls._encode(codec, 1, tone)
        tone_1b = cls._encode(codec, 1, tone)
        tone_4 = cls._encode(codec, 4, tone)
        tone_4b = cls._encode(codec, 4, tone)
        path = experiment_path(ROOT, "checkpoint.pt")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        stored_keys = sorted(key for key in payload.keys() if key != "weights")
        weight_count = len(payload["weights"])
        del payload
        four = runs[4][0]
        one = runs[1][0]
        differing = []
        for index, spec in enumerate(PATTERNS):
            changed = {
                field: one["hashes"][field][index] != four["hashes"][field][index]
                for field in FIELDS
            }
            if any(changed.values()):
                differing.append({"name": spec["name"], "changed": changed})
        rows = []
        for example, wave in zip(four["examples"], rendered):
            rows.append(
                {
                    "name": example["name"],
                    "split": example["split"],
                    "hashes": {field: tensor_sha256(example[field]) for field in FIELDS},
                    "user_wave_sha256": _sha256_bytes(np.ascontiguousarray(wave["user_wave"]).tobytes()),
                    "companion_wave_sha256": _sha256_bytes(np.ascontiguousarray(wave["companion_wave"]).tobytes()),
                    "user_tokens": _token_summary(example["user_tokens"]),
                    "companion_tokens": _token_summary(example["companion_tokens"]),
                    "user_activity": _label_summary(example["user_activity"]),
                    "companion_activity": _label_summary(example["companion_activity"]),
                    "turn": _label_summary(example["turn"]),
                }
            )
        return {
            "threads_before": cls.saved_threads,
            "rendered_repeat_equal": all(
                np.array_equal(left["user_wave"], right["user_wave"]) and np.array_equal(left["companion_wave"], right["companion_wave"])
                for left, right in zip(rendered, rendered_again)
            ),
            "runs": {count: [{"observed_threads": item["observed_threads"], "fingerprint": item["fingerprint"], "hashes": item["hashes"]} for item in items] for count, items in runs.items()},
            "examples": four["examples"],
            "label_distribution": four["label_distribution"],
            "rows": rows,
            "differing": differing,
            "labels_same_across_threads": all(
                runs[left][0]["hashes"][field] == runs[right][0]["hashes"][field]
                for field in LABEL_FIELDS
                for left, right in ((1, 2), (1, 4), (2, 4))
            ),
            "silence_repeat_equal": bool(torch.equal(silence_1, silence_1b)),
            "silence_threads_equal": bool(torch.equal(silence_1, silence_4)),
            "silence_shape": tuple(int(item) for item in silence_1.shape),
            "tone_repeat_1": bool(torch.equal(tone_1, tone_1b)),
            "tone_repeat_4": bool(torch.equal(tone_4, tone_4b)),
            "tone_threads_equal": bool(torch.equal(tone_1, tone_4)),
            "tone_shape": tuple(int(item) for item in tone_1.shape),
            "checkpoint_metadata_keys": stored_keys,
            "checkpoint_weight_count": weight_count,
            "results_contains_token_arrays": "user_tokens" in (ROOT / "reports" / "md028_training_results.json").read_text(encoding="utf-8"),
        }

    @classmethod
    def _print_report(cls):
        evidence = cls.evidence
        print(
            "MD029B2_ENV",
            platform.platform(),
            platform.machine(),
            platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", ""),
            platform.python_version(),
            version("torch"),
            version("numpy"),
            version("torchaudio"),
            version("encodec"),
            f"threads_restored={torch.get_num_threads()}",
            f"threads_before={evidence['threads_before']}",
        )
        print(
            "MD029B2_DATASET",
            f"waves_repeat={evidence['rendered_repeat_equal']}",
            f"labels_same_across_threads={evidence['labels_same_across_threads']}",
            f"differing={evidence['differing']}",
        )
        print("MD029B2_LABELS", json.dumps(evidence["label_distribution"], sort_keys=True))
        print(
            "MD029B2_ENCODE",
            f"silence_repeat={evidence['silence_repeat_equal']}",
            f"silence_1_vs_4={evidence['silence_threads_equal']}",
            f"silence_shape={evidence['silence_shape']}",
            f"tone_repeat_1={evidence['tone_repeat_1']}",
            f"tone_repeat_4={evidence['tone_repeat_4']}",
            f"tone_1_vs_4={evidence['tone_threads_equal']}",
            f"tone_shape={evidence['tone_shape']}",
        )
        print(
            "MD029B2_ARTIFACTS",
            evidence["checkpoint_metadata_keys"],
            evidence["checkpoint_weight_count"],
            f"results_contains_token_arrays={evidence['results_contains_token_arrays']}",
        )
        for count, items in evidence["runs"].items():
            for index, item in enumerate(items):
                print("MD029B2_THREADS", count, index, item["observed_threads"], item["fingerprint"])
        for row in evidence["rows"]:
            print("MD029B2_ROW", json.dumps(row, sort_keys=True))

    def test_repeated_generation_is_deterministic(self):
        one = self.evidence["runs"][1]
        four = self.evidence["runs"][4]
        self.assertEqual(one[0]["fingerprint"], one[1]["fingerprint"])
        self.assertEqual(four[0]["fingerprint"], four[1]["fingerprint"])
        self.assertEqual(one[0]["fingerprint"], HISTORICAL_FINGERPRINT)
        self.assertEqual(four[0]["fingerprint"], WINDOWS_FOUR_THREAD_FINGERPRINT)
        self.assertTrue(self.evidence["rendered_repeat_equal"])
        self.assertEqual(torch.get_num_threads(), self.saved_threads)

    def test_labels_match_integer_bounds_and_saved_counts(self):
        for spec, row in zip(PATTERNS, self.evidence["rows"]):
            expected = _integer_labels(spec, CONTEXT_FRAMES)
            rendered = render_pattern(spec, CONTEXT_FRAMES)
            for field in ("user_activity", "companion_activity", "turn"):
                self.assertTrue(np.array_equal(rendered[field], expected[field]))
                values, counts = np.unique(expected[field], return_counts=True)
                self.assertEqual(row[field]["counts"], {str(int(key)): int(value) for key, value in zip(values, counts)})
        self.assertEqual(self.evidence["label_distribution"], SAVED_LABEL_COUNTS)

    def test_thread_count_changes_encoded_tokens_and_not_labels(self):
        runs = self.evidence["runs"]
        self.assertEqual(set(runs), {1, 2, 4})
        for count, items in runs.items():
            for item in items:
                self.assertEqual(item["observed_threads"], count)
        self.assertEqual(runs[2][0]["fingerprint"], WINDOWS_FOUR_THREAD_FINGERPRINT)
        self.assertTrue(self.evidence["labels_same_across_threads"])
        self.assertTrue(self.evidence["differing"])
        for row in self.evidence["differing"]:
            self.assertFalse(any(row["changed"][field] for field in LABEL_FIELDS))
            self.assertTrue(any(row["changed"][field] for field in TOKEN_FIELDS))

    def test_one_waveform_encodes_deterministically(self):
        self.assertTrue(self.evidence["silence_repeat_equal"])
        self.assertTrue(self.evidence["tone_repeat_1"])
        self.assertTrue(self.evidence["tone_repeat_4"])
        self.assertFalse(self.evidence["tone_threads_equal"])
        self.assertEqual(self.evidence["silence_shape"][-1], 8)
        self.assertEqual(self.evidence["tone_shape"][-1], 8)

    def test_fingerprint_uses_tokens_and_labels_and_original_arrays_are_absent(self):
        dataset_examples = self.evidence["examples"]
        self.assertEqual(dataset_fingerprint(dataset_examples), WINDOWS_FOUR_THREAD_FINGERPRINT)
        digest = hashlib.sha256()
        for example in dataset_examples:
            digest.update(example["name"].encode("utf-8"))
            digest.update(example["split"].encode("utf-8"))
            for field in FIELDS:
                digest.update(example[field].detach().cpu().contiguous().numpy().tobytes())
        self.assertEqual(digest.hexdigest(), dataset_fingerprint(dataset_examples))
        changed = [dict(item) for item in dataset_examples]
        changed[0]["user_tokens"] = changed[0]["user_tokens"].clone()
        changed[0]["user_tokens"][0, 0] += 1
        self.assertNotEqual(dataset_fingerprint(changed), WINDOWS_FOUR_THREAD_FINGERPRINT)
        self.assertNotIn("user_tokens", self.evidence["checkpoint_metadata_keys"])
        self.assertNotIn("companion_tokens", self.evidence["checkpoint_metadata_keys"])
        self.assertFalse(self.evidence["results_contains_token_arrays"])
        self.assertGreater(self.evidence["checkpoint_weight_count"], 0)


if __name__ == "__main__":
    unittest.main()
