"""PyTorch 2.2.2 CPU dataset reproduction. Does not train."""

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

from microduplex.live_pipeline import (  # noqa: E402
    FROZEN_ENCODEC_BYTES,
    FROZEN_ENCODEC_SHA256,
    load_frozen_codec,
    require_frozen_encodec_checkpoint,
)
from microduplex.md028_experiment import (  # noqa: E402
    CONTEXT_FRAMES,
    PATTERNS,
    dataset_fingerprint,
    generate_dataset,
    render_pattern,
    tensor_sha256,
)

HISTORICAL_FINGERPRINT = "9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af"
WINDOWS_211_ONE_THREAD = "9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af"
WINDOWS_211_FOUR_THREAD = "9f57709be22d31a2aa6b6de2f6bcf9e0b77ccf34d2eb189f0655cfc6b316edf2"
FIELDS = ("user_tokens", "companion_tokens", "user_activity", "companion_activity", "turn")
ARTIFACT_DIR = ROOT / "artifacts" / "md029b5"
DATASET_PATH = ARTIFACT_DIR / "dataset.pt"
MANIFEST_PATH = ARTIFACT_DIR / "manifest.json"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _component_hashes(examples: list[dict]) -> list[dict]:
    rows = []
    for example in examples:
        rows.append(
            {
                "name": example["name"],
                "split": example["split"],
                "hashes": {field: tensor_sha256(example[field]) for field in FIELDS},
                "user_shape": tuple(int(item) for item in example["user_tokens"].shape),
                "companion_shape": tuple(int(item) for item in example["companion_tokens"].shape),
                "user_dtype": str(example["user_tokens"].dtype).replace("torch.", ""),
                "companion_dtype": str(example["companion_tokens"].dtype).replace("torch.", ""),
                "activity_dtype": str(example["user_activity"].dtype).replace("torch.", ""),
                "turn_dtype": str(example["turn"].dtype).replace("torch.", ""),
            }
        )
    return rows


class Torch222ReproductionTests(unittest.TestCase):
    evidence: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.saved_threads = torch.get_num_threads()
        try:
            cls.evidence = cls._collect()
        finally:
            torch.set_num_threads(cls.saved_threads)
        cls._maybe_export()
        cls._print_report()

    @classmethod
    def _run(cls, codec, count: int) -> dict:
        torch.set_num_threads(count)
        dataset = generate_dataset(codec, CONTEXT_FRAMES)
        return {
            "observed_threads": torch.get_num_threads(),
            "fingerprint": dataset["fingerprint"],
            "examples": dataset["examples"],
            "train_count": dataset["train_count"],
            "validation_count": dataset["validation_count"],
            "example_count": dataset["example_count"],
            "rows": _component_hashes(dataset["examples"]),
        }

    @classmethod
    def _collect(cls) -> dict:
        checkpoint = require_frozen_encodec_checkpoint()
        codec = load_frozen_codec()
        rendered = [render_pattern(spec, CONTEXT_FRAMES) for spec in PATTERNS]
        rendered_again = [render_pattern(spec, CONTEXT_FRAMES) for spec in PATTERNS]
        waveform_hashes = [
            {
                "name": spec["name"],
                "user_wave_sha256": _sha256_bytes(np.ascontiguousarray(wave["user_wave"], dtype=np.float32).tobytes()),
                "companion_wave_sha256": _sha256_bytes(np.ascontiguousarray(wave["companion_wave"], dtype=np.float32).tobytes()),
                "user_wave_shape": tuple(int(item) for item in wave["user_wave"].shape),
                "user_wave_dtype": str(wave["user_wave"].dtype),
            }
            for spec, wave in zip(PATTERNS, rendered)
        ]
        one = [cls._run(codec, 1), cls._run(codec, 1)]
        four = [cls._run(codec, 4), cls._run(codec, 4)]
        return {
            "checkpoint": str(checkpoint),
            "checkpoint_bytes": checkpoint.stat().st_size,
            "checkpoint_sha256": _sha256_file(checkpoint),
            "waves_repeat": all(
                np.array_equal(left["user_wave"], right["user_wave"]) and np.array_equal(left["companion_wave"], right["companion_wave"])
                for left, right in zip(rendered, rendered_again)
            ),
            "waveform_hashes": waveform_hashes,
            "one": one,
            "four": four,
            "threads_before": cls.saved_threads,
        }

    @classmethod
    def _matching_runs(cls):
        found = []
        for label, runs in (("1", cls.evidence["one"]), ("4", cls.evidence["four"])):
            if runs[0]["fingerprint"] == HISTORICAL_FINGERPRINT:
                found.append((label, runs[0]))
        return found

    @classmethod
    def _maybe_export(cls):
        found = cls._matching_runs()
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        if not found:
            if DATASET_PATH.exists():
                DATASET_PATH.unlink()
            if MANIFEST_PATH.exists():
                MANIFEST_PATH.unlink()
            cls.evidence["exported"] = False
            return
        label, run = found[-1]
        examples = [
            {
                "name": example["name"],
                "split": example["split"],
                "user_tokens": example["user_tokens"].detach().cpu().contiguous(),
                "companion_tokens": example["companion_tokens"].detach().cpu().contiguous(),
                "user_activity": example["user_activity"].detach().cpu().contiguous(),
                "companion_activity": example["companion_activity"].detach().cpu().contiguous(),
                "turn": example["turn"].detach().cpu().contiguous(),
            }
            for example in run["examples"]
        ]
        payload = {
            "format": "md029b5-synthetic-dataset-1",
            "fingerprint": run["fingerprint"],
            "threads": int(label),
            "examples": examples,
        }
        torch.save(payload, DATASET_PATH)
        manifest = {
            "format": payload["format"],
            "fingerprint": run["fingerprint"],
            "threads": int(label),
            "matching_threads": [int(item[0]) for item in found],
            "dataset_sha256": _sha256_file(DATASET_PATH),
            "dataset_bytes": DATASET_PATH.stat().st_size,
            "encodec_sha256": cls.evidence["checkpoint_sha256"],
            "encodec_bytes": cls.evidence["checkpoint_bytes"],
            "components": run["rows"],
            "waveform_hashes": cls.evidence["waveform_hashes"],
            "python": platform.python_version(),
            "torch": torch.__version__,
            "system": platform.system(),
            "historical_match": True,
        }
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        cls.evidence["exported"] = True
        cls.evidence["export_threads"] = int(label)

    @classmethod
    def _print_report(cls):
        print(
            "MD029B5_ENV",
            platform.platform(),
            platform.machine(),
            platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", ""),
            platform.python_version(),
            torch.__version__,
            version("torchaudio"),
            version("numpy"),
            version("encodec"),
            version("einops"),
            f"threads_before={cls.evidence['threads_before']}",
            f"threads_restored={torch.get_num_threads()}",
            f"cuda={torch.cuda.is_available()}",
            f"mkldnn={torch.backends.mkldnn.is_available()}/{torch.backends.mkldnn.enabled}",
            f"mkl={torch.backends.mkl.is_available()}",
        )
        for label, runs in (("1", cls.evidence["one"]), ("4", cls.evidence["four"])):
            for index, run in enumerate(runs):
                print(
                    "MD029B5_RUN",
                    label,
                    index,
                    run["observed_threads"],
                    run["fingerprint"],
                    f"historical={run['fingerprint'] == HISTORICAL_FINGERPRINT}",
                    f"win211_1={run['fingerprint'] == WINDOWS_211_ONE_THREAD}",
                    f"win211_4={run['fingerprint'] == WINDOWS_211_FOUR_THREAD}",
                    run["example_count"],
                    run["train_count"],
                    run["validation_count"],
                )
        print("MD029B5_EXPORTED", cls.evidence["exported"], cls.evidence.get("export_threads"))
        for row in cls.evidence["waveform_hashes"]:
            print("MD029B5_WAVE", json.dumps(row, sort_keys=True))
        for row in cls.evidence["four"][0]["rows"]:
            print("MD029B5_ROW4", json.dumps(row, sort_keys=True))
        for row in cls.evidence["one"][0]["rows"]:
            print("MD029B5_ROW1", json.dumps({"name": row["name"], "hashes": row["hashes"]}, sort_keys=True))

    def test_pinned_versions(self):
        self.assertEqual(platform.python_version(), "3.12.10")
        self.assertEqual(torch.__version__, "2.2.2+cpu")
        self.assertEqual(version("torchaudio"), "2.2.2+cpu")
        self.assertEqual(version("encodec"), "0.1.1")
        self.assertEqual(version("numpy"), "1.26.4")
        self.assertFalse(torch.cuda.is_available())
        self.assertTrue(torch.backends.mkldnn.is_available())
        self.assertTrue(torch.backends.mkl.is_available())
        self.assertEqual(torch.get_num_threads(), self.saved_threads)

    def test_frozen_encodec_checkpoint(self):
        self.assertEqual(self.evidence["checkpoint_bytes"], FROZEN_ENCODEC_BYTES)
        self.assertEqual(self.evidence["checkpoint_sha256"], FROZEN_ENCODEC_SHA256)
        again = require_frozen_encodec_checkpoint()
        self.assertEqual(again.stat().st_size, FROZEN_ENCODEC_BYTES)

    def test_repeated_generation_is_deterministic(self):
        for runs in (self.evidence["one"], self.evidence["four"]):
            self.assertEqual(runs[0]["fingerprint"], runs[1]["fingerprint"])
            self.assertEqual(runs[0]["rows"], runs[1]["rows"])
            self.assertEqual(runs[0]["observed_threads"], runs[1]["observed_threads"])
        self.assertEqual(self.evidence["one"][0]["observed_threads"], 1)
        self.assertEqual(self.evidence["four"][0]["observed_threads"], 4)
        self.assertTrue(self.evidence["waves_repeat"])

    def test_counts_shapes_and_label_hashes(self):
        for runs in (self.evidence["one"], self.evidence["four"]):
            run = runs[0]
            self.assertEqual((run["example_count"], run["train_count"], run["validation_count"]), (12, 8, 4))
            for row in run["rows"]:
                self.assertEqual(row["user_shape"], (150, 8))
                self.assertEqual(row["companion_shape"], (150, 8))
                self.assertEqual(row["user_dtype"], "int64")
                self.assertEqual(row["companion_dtype"], "int64")
                self.assertEqual(row["activity_dtype"], "int64")
                self.assertEqual(row["turn_dtype"], "int64")
        one_labels = [{field: row["hashes"][field] for field in ("user_activity", "companion_activity", "turn")} for row in self.evidence["one"][0]["rows"]]
        four_labels = [{field: row["hashes"][field] for field in ("user_activity", "companion_activity", "turn")} for row in self.evidence["four"][0]["rows"]]
        self.assertEqual(one_labels, four_labels)
        for row in self.evidence["waveform_hashes"]:
            self.assertEqual(row["user_wave_shape"], (48000,))
            self.assertEqual(row["user_wave_dtype"], "float32")

    def test_fingerprints_match_history_at_one_and_four_threads(self):
        one = self.evidence["one"][0]["fingerprint"]
        four = self.evidence["four"][0]["fingerprint"]
        self.assertEqual(one, HISTORICAL_FINGERPRINT)
        self.assertEqual(four, HISTORICAL_FINGERPRINT)
        self.assertEqual(one, WINDOWS_211_ONE_THREAD)
        self.assertEqual(four, WINDOWS_211_ONE_THREAD)
        self.assertNotEqual(four, WINDOWS_211_FOUR_THREAD)

    def test_canonical_export_follows_the_fingerprint(self):
        matched = bool(self._matching_runs())
        self.assertEqual(self.evidence["exported"], matched)
        if not matched:
            self.assertFalse(DATASET_PATH.exists())
            self.assertFalse(MANIFEST_PATH.exists())
            return
        loaded = torch.load(DATASET_PATH, map_location="cpu")
        self.assertEqual(loaded["fingerprint"], HISTORICAL_FINGERPRINT)
        self.assertEqual(dataset_fingerprint(loaded["examples"]), HISTORICAL_FINGERPRINT)
        self.assertEqual(len(loaded["examples"]), 12)
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(manifest["dataset_sha256"], _sha256_file(DATASET_PATH))
        self.assertEqual(manifest["encodec_sha256"], FROZEN_ENCODEC_SHA256)
        before = DATASET_PATH.read_bytes()
        self.assertEqual(_sha256_file(DATASET_PATH), manifest["dataset_sha256"])
        self.assertEqual(DATASET_PATH.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
