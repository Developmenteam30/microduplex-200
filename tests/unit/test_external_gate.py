import sys
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.external_audio import convert_pcm16_rate, write_pcm16_wav  # noqa: E402
from microduplex.external_gate import evaluate_external_gate, split_integrity  # noqa: E402
from microduplex.project_gate import operation_allowed, project_status  # noqa: E402
from microduplex.speech_qc import analyze_wav  # noqa: E402


def _evidence(**overrides) -> dict:
    payload = {
        "dataset_id": "google/fleurs",
        "revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "audio_licence": "CC-BY-4.0",
        "audio_licence_evidence_url": "https://huggingface.co/datasets/google/fleurs/raw/main/README.md",
        "attribution": "Conneau et al., FLEURS, arXiv:2205.12446.",
        "text_licence_separated": True,
        "text_used": False,
        "audio_validation_passed": True,
        "splits": {"train": 1835, "validation": 1, "test": 1},
        "speaker_id_field": None,
        "claims_speaker_independent": False,
    }
    payload.update(overrides)
    return payload


class ExternalGateTests(unittest.TestCase):
    def test_external_gate_does_not_open_the_participant_hold(self):
        decision = evaluate_external_gate(_evidence())
        self.assertTrue(decision["ready"])
        self.assertFalse(decision["opens_participant_gate"])
        self.assertFalse(decision["training_started"])
        self.assertEqual(project_status()["status"], "PROJECT_ACTIVE")
        self.assertFalse(operation_allowed("md003b_training"))
        self.assertFalse(operation_allowed("dataset_acceptance"))

    def test_external_gate_stays_closed_without_eval_splits_or_text_separation(self):
        missing = evaluate_external_gate(_evidence(splits={"train": 10, "validation": 0, "test": 0}))
        self.assertFalse(missing["ready"])
        self.assertIn("missing_split:validation", missing["issues"])
        self.assertIn("missing_split:test", missing["issues"])
        text = evaluate_external_gate(_evidence(text_used=True))
        self.assertIn("text_used_without_separate_review", text["issues"])
        claimed = evaluate_external_gate(_evidence(claims_speaker_independent=True))
        self.assertIn("speaker_independence_overclaimed", claimed["issues"])
        consented = evaluate_external_gate(_evidence(consent_record_id="made-up"))
        self.assertIn("participant_fields", consented["issues"])

    def test_official_splits_are_not_reassigned_and_speakers_are_not_invented(self):
        rows = [
            {"config": "hi_in", "source_filename": "a.wav", "source_container": "train-00000-of-00001.parquet", "original_split": "train", "local_split": "train", "speaker_pseudonym": None},
            {"config": "hi_in", "source_filename": "b.wav", "source_container": "validation-00000-of-00001.parquet", "original_split": "validation", "local_split": "validation", "speaker_pseudonym": None},
        ]
        self.assertEqual(split_integrity(rows)["issues"], [])
        self.assertEqual(split_integrity(rows)["speaker_independence"], "unknown")
        moved = [{**rows[0], "local_split": "test"}]
        self.assertIn("split_reassigned", split_integrity(moved)["issues"])
        invented = [{**rows[0], "speaker_pseudonym": "spk-made-up"}]
        self.assertIn("invented_speaker", split_integrity(invented)["issues"])
        leaked = rows + [{**rows[0], "original_split": "test", "local_split": "test", "source_container": "test-00000-of-00001.parquet"}]
        self.assertIn("file_in_two_splits", split_integrity(leaked)["issues"])

    def test_conversion_is_reproducible_and_leaves_the_source_bytes_unchanged(self):
        import tempfile
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            source = root / "source.wav"
            samples = [0.2 if index % 40 < 20 else -0.2 for index in range(3200)]
            write_pcm16_wav(source, samples, 16000)
            before = source.read_bytes()
            with wave.open(str(source), "rb") as handle:
                frames = handle.readframes(handle.getnframes())
                source_count = handle.getnframes()
            first = convert_pcm16_rate(frames, 16000, 24000)
            second = convert_pcm16_rate(frames, 16000, 24000)
            self.assertEqual(first, second)
            self.assertEqual(source.read_bytes(), before)
            converted = root / "converted.wav"
            with wave.open(str(converted), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(24000)
                handle.writeframes(first)
            report = analyze_wav(converted)
            self.assertEqual(report.sample_rate, 24000)
            self.assertEqual(report.channels, 1)
            self.assertEqual(report.sample_width_bytes, 2)
            self.assertFalse(report.clipped)
            self.assertFalse(report.silent)
            expected = round(source_count * 24000 / 16000)
            self.assertLessEqual(abs(len(first) // 2 - expected), 2)


if __name__ == "__main__":
    unittest.main()
