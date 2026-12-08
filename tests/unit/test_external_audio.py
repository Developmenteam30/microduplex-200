import sys
import unittest
import wave
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.external_audio import (  # noqa: E402
    convert_pcm16_rate,
    local_split_for_speaker,
    provenance_allows_download,
    resample_linear,
    sha256_file,
    write_pcm16_wav,
)
from microduplex.speech_qc import analyze_wav  # noqa: E402


def _record(**overrides) -> dict:
    payload = {
        "dataset_id": "google/fleurs",
        "licence_name": "CC-BY-4.0",
        "revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "source_url": "https://huggingface.co/datasets/google/fleurs",
        "licence_evidence_url": "https://huggingface.co/datasets/google/fleurs/raw/main/README.md",
        "upstream_recorded": True,
        "split": "train",
    }
    payload.update(overrides)
    return payload


class ExternalAudioTests(unittest.TestCase):
    def test_provenance_gate_blocks_unverified_and_uncleared_sets(self):
        self.assertEqual(provenance_allows_download(_record()), [])
        self.assertIn("revision_missing", provenance_allows_download(_record(revision="")))
        self.assertIn("licence_not_cc_by_4", provenance_allows_download(_record(licence_name="CC0-1.0")))
        self.assertIn("upstream_not_recorded", provenance_allows_download(_record(upstream_recorded=False)))
        self.assertIn("split_not_train", provenance_allows_download(_record(split="test")))
        self.assertIn("dataset_blocked", provenance_allows_download(_record(dataset_id="common-voice-scripted-27-hindi")))
        self.assertIn("dataset_blocked", provenance_allows_download(_record(dataset_id="kathbath-hindi")))
        self.assertIn("participant_consent_fields_not_accepted", provenance_allows_download(_record(consent_record_id="made-up")))

    def test_conversion_writes_24k_mono_without_changing_the_source(self):
        with self._dir() as raw:
            root = Path(raw)
            source = root / "source.wav"
            samples = [0.2 if index % 20 < 10 else -0.2 for index in range(16000)]
            write_pcm16_wav(source, samples, 16000)
            before = sha256_file(source)
            converted = resample_linear(samples, 16000, 24000)
            destination = root / "converted.wav"
            write_pcm16_wav(destination, converted, 24000)
            report = analyze_wav(destination)
            self.assertEqual(sha256_file(source), before)
            self.assertEqual(report.sample_rate, 24000)
            self.assertEqual(report.channels, 1)
            self.assertEqual(report.sample_width_bytes, 2)
            self.assertGreater(report.duration_seconds, 0.9)
            with wave.open(str(source), "rb") as handle:
                self.assertEqual(handle.getframerate(), 16000)
                source_frames = handle.readframes(handle.getnframes())
            converted_bytes = convert_pcm16_rate(source_frames, 16000, 24000)
            self.assertGreater(len(converted_bytes), len(source_frames))

    def test_missing_speaker_id_is_not_invented_and_known_ids_stay_in_one_split(self):
        seen = {}
        self.assertIsNone(local_split_for_speaker(None, seen, "train"))
        self.assertEqual(local_split_for_speaker("spk-1", seen, "train"), "train")
        with self.assertRaises(ValueError):
            local_split_for_speaker("spk-1", seen, "test")

    def _dir(self):
        import tempfile
        return tempfile.TemporaryDirectory()


if __name__ == "__main__":
    unittest.main()
