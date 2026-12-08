import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.external_audio import sha256_file, write_pcm16_wav  # noqa: E402
from microduplex.fleurs_train import precheck  # noqa: E402
from microduplex.project_gate import operation_allowed, project_status  # noqa: E402


def _row(path: Path, language: str, config: str, split: str) -> dict:
    return {
        "revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "config": config,
        "language": language,
        "original_split": split,
        "local_split": split,
        "source_filename": "clip.wav",
        "usable": True,
        "converted_sha256": sha256_file(path),
    }


class FleursTrainCheckTests(unittest.TestCase):
    def test_train_list_excludes_other_splits_and_bad_files(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            self._layout(root)
            hindi = root / "datasets/processed/fleurs/hi_in/00000.wav"
            write_pcm16_wav(hindi, [0.2, -0.2] * 80, 24000)
            english = root / "datasets/processed/fleurs/en_us/00000.wav"
            write_pcm16_wav(english, [0.1, -0.1] * 80, 24000)
            validation = root / "datasets/processed/fleurs/hi_in/validation/00000.wav"
            write_pcm16_wav(validation, [0.2, -0.2] * 80, 24000)
            test = root / "datasets/processed/fleurs/en_us/test/00000.wav"
            write_pcm16_wav(test, [0.1, -0.1] * 80, 24000)
            self._manifests(root, hindi, english, validation, test)
            result = precheck(root)
            self.assertTrue(result["ok"], result["issues"])
            self.assertEqual(result["counts"], {"train": 2, "validation": 1, "test": 1})
            self.assertTrue(all(row["split"] == "train" for row in result["rows"]["train"]))
            self.assertTrue(all("validation" not in row["path"].parts and "test" not in row["path"].parts for row in result["rows"]["train"]))

    def test_checksum_or_missing_language_stops_the_check(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            self._layout(root)
            hindi = root / "datasets/processed/fleurs/hi_in/00000.wav"
            write_pcm16_wav(hindi, [0.2, -0.2] * 80, 24000)
            english = root / "datasets/processed/fleurs/en_us/00000.wav"
            write_pcm16_wav(english, [0.1, -0.1] * 80, 24000)
            validation = root / "datasets/processed/fleurs/hi_in/validation/00000.wav"
            write_pcm16_wav(validation, [0.2, -0.2] * 80, 24000)
            test = root / "datasets/processed/fleurs/en_us/test/00000.wav"
            write_pcm16_wav(test, [0.1, -0.1] * 80, 24000)
            self._manifests(root, hindi, english, validation, test)
            broken = dict(_row(hindi, "english", "en_us", "train"))
            broken["converted_sha256"] = "0" * 64
            train_path = root / "datasets/external/fleurs/manifest.jsonl"
            rows = [json.loads(line) for line in train_path.read_text().splitlines()]
            rows[1] = broken
            train_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            result = precheck(root)
            self.assertFalse(result["ok"])
            self.assertTrue(any(issue.startswith("checksum_mismatch") for issue in result["issues"]))

    def test_participant_training_stays_closed(self):
        self.assertEqual(project_status()["status"], "PROJECT_ACTIVE")
        self.assertFalse(operation_allowed("md003b_training"))

    def _layout(self, root: Path) -> None:
        for relative in (
            "datasets/external/fleurs/hi_in/original",
            "datasets/external/fleurs/en_us/original",
            "datasets/external/fleurs/hi_in/validation/original",
            "datasets/external/fleurs/en_us/test/original",
            "datasets/processed/fleurs/hi_in/validation",
            "datasets/processed/fleurs/en_us/test",
            "datasets/external/fleurs",
            "docs",
        ):
            (root / relative).mkdir(parents=True, exist_ok=True)
        for name in (
            "datasets/external/fleurs/hi_in/original/00000-clip.wav",
            "datasets/external/fleurs/en_us/original/00000-clip.wav",
            "datasets/external/fleurs/hi_in/validation/original/00000-clip.wav",
            "datasets/external/fleurs/en_us/test/original/00000-clip.wav",
        ):
            (root / name).write_bytes(b"not-read")
        for relative in (
            "datasets/external/fleurs/LICENCE_RECORD.txt",
            "docs/MD003B1_ATTRIBUTION.md",
            "docs/MD003B2_LICENSE_PROVENANCE.md",
        ):
            (root / relative).write_text("record", encoding="utf-8")

    def _manifests(self, root, hindi, english, validation, test) -> None:
        train = [_row(hindi, "hindi", "hi_in", "train"), _row(english, "english", "en_us", "train")]
        evaluation = [
            _row(validation, "hindi", "hi_in", "validation"),
            _row(test, "english", "en_us", "test"),
            {**_row(hindi, "hindi", "hi_in", "train"), "usable": False, "original_split": "train", "local_split": "train"},
        ]
        (root / "datasets/external/fleurs/manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in train), encoding="utf-8")
        (root / "datasets/external/fleurs/eval_manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in evaluation), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
