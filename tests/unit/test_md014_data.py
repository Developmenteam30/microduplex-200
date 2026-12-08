"""MD-014 data-governance checks. No download and no recruitment."""

import array
import hashlib
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.md014_quality import check_record, duplicate_ids, inspect_wav, split_leaks  # noqa: E402
from microduplex.md014_register import REGISTER  # noqa: E402

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _wav(path: Path, *, channels: int, rate: int, left: int, right: int, frames: int) -> None:
    samples = array.array("h")
    for _ in range(frames):
        samples.append(left)
        if channels == 2:
            samples.append(right)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())


def _row() -> dict:
    return {
        "conversation_id": "c1",
        "recording_id": "r1",
        "speaker_id": ["s1", "s2"],
        "channel_id": [0, 1],
        "sample_rate": 24000,
        "bit_depth": 16,
        "duration": 1.0,
        "language": "hinglish",
        "device": "fixture",
        "recording_environment": "quiet",
        "provenance_reference": "fixture-not-a-corpus",
        "consent_reference": "not-a-real-consent",
        "recording_timestamp": "2026-12-07T00:00:00Z",
        "split": "train",
        "user_audio_path": "user.wav",
        "companion_audio_path": "companion.wav",
        "user_speaker": "s1",
        "companion_speaker": "s2",
        "segments": [
            {"start": 0.0, "end": 0.4, "speaker": "s1", "event_type": "SPEECH", "language": "hindi"},
            {"start": 0.2, "end": 0.5, "speaker": "s2", "event_type": "OVERLAP", "language": "english"},
        ],
    }


class Md014DataTests(unittest.TestCase):
    def test_register_and_frozen_files(self):
        self.assertTrue(REGISTER)
        self.assertFalse(any(row["approved_for_training"] or row["status"] == "APPROVED_FOR_REVIEW" for row in REGISTER))
        self.assertTrue(all(row["downloaded"] is False for row in REGISTER))
        self.assertEqual(_sha(ROOT / "microduplex" / "dialogue_d1.py"), "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa")
        self.assertEqual(_sha(ROOT / "microduplex" / "encodec_stream.py"), "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953")
        self.assertEqual(_sha(CHECKPOINT), "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf")
        text = (ROOT / "configs" / "candidate_c_training.yaml").read_text(encoding="utf-8")
        self.assertIn("configuration_sha256: f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220", text)
        hold = (ROOT / "docs" / "MD003A5_PROJECT_HOLD.md").read_text(encoding="utf-8")
        self.assertIn("PROJECT_HOLD", hold)

    def test_consent_and_leak_checks(self):
        self.assertIn("consent_reference", check_record(_row(), consent_approved=False))
        self.assertNotIn("consent_reference", check_record(_row(), consent_approved=True))
        bad = _row()
        bad["consent_reference"] = "synthetic"
        bad["provenance_reference"] = "simulated"
        bad["user_speaker"] = bad["companion_speaker"] = "s1"
        bad["segments"][1]["end"] = 0.1
        issues = check_record(bad, consent_approved=True)
        self.assertIn("consent_reference", issues)
        self.assertIn("provenance", issues)
        self.assertIn("speaker_consistency", issues)
        self.assertIn("timestamp_order", issues)
        rows = [_row(), _row()]
        rows[1]["split"] = "test"
        rows[1]["recording_id"] = "r2"
        self.assertTrue(split_leaks(rows))
        self.assertTrue(duplicate_ids([_row(), _row()]))

    def test_wav_checks_do_not_rewrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tone.wav"
            _wav(path, channels=2, rate=24000, left=1000, right=-1000, frames=2400)
            before = path.read_bytes()
            report = inspect_wav(path)
            self.assertTrue(report["ok"])
            self.assertEqual(path.read_bytes(), before)
            silent = Path(directory) / "silent.wav"
            _wav(silent, channels=2, rate=16000, left=0, right=0, frames=1600)
            issues = inspect_wav(silent)["issues"]
            self.assertIn("silence", issues)
            self.assertIn("sample_rate", issues)
            clipped = Path(directory) / "clip.wav"
            _wav(clipped, channels=2, rate=24000, left=32767, right=32767, frames=480)
            clip_issues = inspect_wav(clipped)["issues"]
            self.assertIn("clipping", clip_issues)
            self.assertIn("channels_identical", clip_issues)

    def test_sources_do_not_train_or_download(self):
        for name in ("md014_register.py", "md014_quality.py"):
            text = (ROOT / "microduplex" / name).read_text(encoding="utf-8")
            self.assertNotIn("optimizer.step", text)
            self.assertNotIn("urlretrieve", text)


if __name__ == "__main__":
    unittest.main()
