import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.manifest import validate_manifest  # noqa: E402


def write_wav(path: Path, rate: int = 24000, channels: int = 2, seconds: float = 1.0) -> None:
    frames = int(rate * seconds)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"\x00\x00" * frames * channels)


def entry(audio_path: str, **overrides) -> dict:
    payload = {
        "recording_id": "sample_001",
        "audio_path": audio_path,
        "sample_rate": 24000,
        "language": "hinglish",
        "speaker_a_channel": 0,
        "speaker_b_channel": 1,
        "speaker_a_id": "speaker_a",
        "speaker_b_id": "speaker_b",
        "transcript_a": "synthetic transcript a",
        "transcript_b": "synthetic transcript b",
        "overlap_segments": [],
        "interruption_segments": [],
        "backchannel_segments": [],
        "consent_status": "approved",
        "split": "validation",
    }
    payload.update(overrides)
    return payload


class ManifestTests(unittest.TestCase):
    def test_valid_synthetic_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wav_path = root / "sample_001.wav"
            write_wav(wav_path)
            report = validate_manifest([entry("sample_001.wav")], root)
            self.assertTrue(report.ok, report.to_dict())

    def test_missing_file_invalid_channels_rate_language_split_and_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = validate_manifest(
                [
                    entry(
                        "missing.wav",
                        recording_id="bad",
                        sample_rate=16000,
                        language="",
                        speaker_a_channel=0,
                        speaker_b_channel=0,
                        split="holdout",
                        overlap_segments=[{"start": 2, "end": 1}],
                        consent_status="unknown",
                    )
                ],
                root,
            )
            codes = {issue.code for issue in report.issues}
            self.assertIn("missing_file", codes)
            self.assertIn("invalid_channel", codes)
            self.assertIn("incorrect_sample_rate", codes)
            self.assertIn("missing_or_invalid_language", codes)
            self.assertIn("invalid_split", codes)
            self.assertIn("invalid_timestamp", codes)
            self.assertIn("consent_not_approved", codes)

    def test_timestamp_past_duration_and_sample_rate_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_wav(root / "short.wav", seconds=0.5)
            report = validate_manifest(
                [
                    entry(
                        "short.wav",
                        recording_id="short",
                        sample_rate=24000,
                        overlap_segments=[{"start": 0.0, "end": 2.0}],
                    )
                ],
                root,
            )
            self.assertIn("invalid_timestamp", {issue.code for issue in report.issues})

    def test_file_sample_rate_disagrees_with_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_wav(root / "low.wav", rate=16000)
            report = validate_manifest([entry("low.wav", recording_id="low", sample_rate=24000)], root)
            self.assertIn("incorrect_sample_rate", {issue.code for issue in report.issues})

    def test_speaker_leakage_between_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_wav(root / "a.wav")
            write_wav(root / "b.wav")
            report = validate_manifest(
                [
                    entry("a.wav", recording_id="train_row", split="train", speaker_a_id="shared", speaker_b_id="only_train"),
                    entry("b.wav", recording_id="test_row", split="test", speaker_a_id="shared", speaker_b_id="only_test"),
                ],
                root,
            )
            leakage = [issue for issue in report.issues if issue.code == "speaker_leakage"]
            self.assertEqual(len(leakage), 1)
            self.assertEqual(leakage[0].recording_id, "test_row")

    def test_jsonl_round_trip_helper(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_wav(root / "sample_001.wav")
            path = root / "manifest.jsonl"
            path.write_text(json.dumps(entry("sample_001.wav")) + "\n", encoding="utf-8")
            from microduplex.manifest import load_manifest

            report = validate_manifest(load_manifest(path), root)
            self.assertTrue(report.ok, report.to_dict())


if __name__ == "__main__":
    unittest.main()
