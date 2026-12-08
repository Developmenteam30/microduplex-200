import math
import sys
import unittest
import wave
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.speech_dataset import speaker_hash, validate_speech_entries  # noqa: E402


def write_pcm(path: Path, samples: list[int], rate: int = 24000, channels: int = 1) -> None:
    payload = array("h", samples)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(payload.tobytes())


def speech_samples(seconds: float = 1.2, rate: int = 24000, frequency: float = 220.0, mark: int = 0) -> list[int]:
    samples = []
    for index in range(int(rate * seconds)):
        moment = index / rate
        if moment < 0.25:
            samples.append(30)
        else:
            samples.append(int(7000 * math.sin(2 * math.pi * frequency * moment)))
    if samples:
        samples[0] = mark
    return samples


def entry(path: str, **overrides) -> dict:
    payload = {
        "recording_id": "clip_001",
        "audio_path": path,
        "sample_rate": 24000,
        "language": "hindi",
        "script": "devanagari",
        "transcript": "नमस्ते",
        "consent_status": "approved",
        "split": "train",
        "speaker_hash": speaker_hash("test-speaker-a"),
    }
    payload.update(overrides)
    return payload


class SpeechDatasetTests(unittest.TestCase):
    def test_devanagari_latin_english_and_hinglish_scripts(self):
        with self._dir() as raw:
            root = self._root(raw)
            write_pcm(root / "a.wav", speech_samples(mark=1))
            write_pcm(root / "b.wav", speech_samples(mark=2))
            write_pcm(root / "c.wav", speech_samples(mark=3))
            write_pcm(root / "d.wav", speech_samples(mark=4))
            rows = [
                entry("a.wav"),
                entry("b.wav", recording_id="latin", script="latin_hindi", transcript="namaste aap", speaker_hash=speaker_hash("b")),
                entry("c.wav", recording_id="english", language="english", script="english", transcript="hello there", speaker_hash=speaker_hash("c")),
                entry("d.wav", recording_id="hinglish", language="hinglish", script="hinglish", transcript="aaj office mein", speaker_hash=speaker_hash("d")),
            ]
            report = validate_speech_entries(rows, root)
            self.assertEqual(report["usable_recordings"], 4, report["issues"])

    def test_consent_sample_rate_integrity_channels_and_duration(self):
        with self._dir() as raw:
            root = self._root(raw)
            write_pcm(root / "low.wav", speech_samples(), rate=16000)
            write_pcm(root / "short.wav", speech_samples(0.4))
            write_pcm(root / "stereo.wav", speech_samples() + speech_samples(), channels=2)
            write_pcm(root / "wide.wav", speech_samples() * 3, channels=3)
            (root / "broken.wav").write_bytes(b"not-a-wav")
            rows = [
                entry("low.wav", recording_id="rate"),
                entry("missing.wav", recording_id="missing"),
                entry("broken.wav", recording_id="broken"),
                entry("short.wav", recording_id="short"),
                entry("stereo.wav", recording_id="stereo", speaker_hash=None, speaker_a_hash=speaker_hash("left"), speaker_b_hash=speaker_hash("right")),
                entry("wide.wav", recording_id="wide"),
                entry("low.wav", recording_id="consent", consent_status="pending"),
                entry("short.wav", recording_id="language", language="spanish"),
                entry("short.wav", recording_id="short"),
            ]
            report = validate_speech_entries(rows, root)
            codes = {issue["code"] for issue in report["issues"]}
            self.assertIn("incorrect_sample_rate", codes)
            self.assertIn("missing_file", codes)
            self.assertIn("unreadable_audio", codes)
            self.assertIn("invalid_duration", codes)
            self.assertIn("invalid_channels", codes)
            self.assertIn("consent_not_approved", codes)
            self.assertIn("invalid_language", codes)
            self.assertIn("duplicate_recording", codes)
            self.assertGreaterEqual(report["consent_rejected"], 1)
            stereo = [issue for issue in report["issues"] if issue["recording_id"] == "stereo"]
            self.assertEqual(stereo, [])

    def test_clipping_silence_and_noise(self):
        with self._dir() as raw:
            root = self._root(raw)
            clipped = speech_samples()
            for index in range(0, len(clipped), 2):
                clipped[index] = 32767
            write_pcm(root / "clip.wav", clipped)
            write_pcm(root / "quiet.wav", [0] * 24000)
            noise = []
            state = 1
            for _ in range(int(24000 * 1.2)):
                state = (1103515245 * state + 12345) & 0x7FFFFFFF
                noise.append((state % 20001) - 10000)
            write_pcm(root / "noise.wav", noise)
            report = validate_speech_entries(
                [
                    entry("clip.wav", recording_id="clip"),
                    entry("quiet.wav", recording_id="quiet"),
                    entry("noise.wav", recording_id="noise"),
                ],
                root,
            )
            codes = {issue["code"] for issue in report["issues"]}
            self.assertIn("clipping", codes)
            self.assertIn("silence", codes)
            self.assertIn("background_noise", codes)

    def test_script_metadata_and_speaker_rules(self):
        with self._dir() as raw:
            root = self._root(raw)
            write_pcm(root / "a.wav", speech_samples(mark=11))
            write_pcm(root / "dup.wav", speech_samples(mark=11))
            write_pcm(root / "b.wav", speech_samples(mark=12))
            write_pcm(root / "train.wav", speech_samples(mark=14))
            write_pcm(root / "c.wav", speech_samples(mark=13))
            shared = speaker_hash("shared-person")
            report = validate_speech_entries(
                [
                    entry("a.wav", recording_id="bad-script", language="english", script="english", transcript="नमस्ते"),
                    entry("b.wav", recording_id="bad-hash", speaker_hash="rahul"),
                    entry("dup.wav", recording_id="dup-bytes", speaker_hash=speaker_hash("other")),
                    entry("train.wav", recording_id="train-speaker", speaker_hash=shared, split="train"),
                    entry("c.wav", recording_id="test-speaker", speaker_hash=shared, split="test"),
                ],
                root,
            )
            codes = {issue["code"] for issue in report["issues"]}
            self.assertIn("script_mismatch", codes)
            self.assertIn("invalid_speaker_hash", codes)
            self.assertIn("duplicate_recording", codes)
            self.assertIn("speaker_leakage", codes)
            self.assertEqual(report["usable_recordings"], 1)

    def test_empty_manifest_is_zero(self):
        report = validate_speech_entries([], Path("."))
        self.assertEqual(report["usable_recordings"], 0)
        self.assertEqual(report["usable_minutes"], 0)
        self.assertEqual(report["speaker_count"], 0)
        self.assertFalse(report["ready_for_md003b"])
        self.assertFalse(report["c1_noise_loss_used_as_evidence"])

    def _dir(self):
        import tempfile
        return tempfile.TemporaryDirectory()

    def _root(self, raw):
        return Path(raw)


if __name__ == "__main__":
    unittest.main()
