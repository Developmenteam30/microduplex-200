import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.acquisition import CONSENT_VERSION, validate_acquisition_entries  # noqa: E402
from microduplex.speech_dataset import load_directory, validate_speech_entries  # noqa: E402
from tests.unit.test_speech_dataset import entry, speech_samples, write_pcm  # noqa: E402


def acquisition_fields(**overrides) -> dict:
    payload = {
        "consent_record_id": "consent-a1b2c3",
        "consent_version": CONSENT_VERSION,
        "permitted_use": ["md003_codec_research"],
        "speaker_hash_method": "sha256-pseudonym",
        "prompt_id": "room-description",
        "withdrawal_status": "active",
        "consent_timestamp": "2026-12-02T12:00:00Z",
    }
    payload.update(overrides)
    return payload


class AcquisitionTests(unittest.TestCase):
    def test_template_is_empty_and_matches_the_draft_version(self):
        template = json.loads((ROOT / "datasets" / "collection" / "manifest_template.json").read_text(encoding="utf-8"))
        self.assertEqual(template["recordings"], [])
        self.assertEqual(template["consent_version"], CONSENT_VERSION)
        self.assertFalse(template["legal_review_completed"])
        loaded = load_directory(ROOT / "datasets" / "collection" / "manifest_template.json", ROOT)
        report = validate_acquisition_entries(loaded, ROOT)
        self.assertEqual(report["usable_recordings"], 0)
        self.assertEqual(report["usable_minutes"], 0)
        self.assertFalse(report["ready_for_md003b"])

    def test_complete_row_passes_speech_and_acquisition_gates(self):
        with self._dir() as raw:
            root = Path(raw)
            write_pcm(root / "take.wav", speech_samples(mark=21))
            row = entry("take.wav", recording_id="take-001", **acquisition_fields())
            report = validate_acquisition_entries([row], root)
            self.assertEqual(report["issues"], [])
            self.assertEqual(report["usable_recordings"], 1)
            self.assertEqual(report["speech_gate_usable_recordings"], 1)
            self.assertFalse(report["ready_for_md003b"])

    def test_consent_workflow_rejects_missing_placeholder_withdrawn_and_raw_name(self):
        with self._dir() as raw:
            root = Path(raw)
            write_pcm(root / "a.wav", speech_samples(mark=31))
            write_pcm(root / "b.wav", speech_samples(mark=32))
            write_pcm(root / "c.wav", speech_samples(mark=33))
            write_pcm(root / "d.wav", speech_samples(mark=34))
            rows = [
                entry("a.wav", recording_id="missing", **acquisition_fields(consent_record_id=None)),
                entry("b.wav", recording_id="placeholder", **acquisition_fields(consent_record_id="template")),
                entry("c.wav", recording_id="withdrawn", **acquisition_fields(withdrawal_status="withdrawn")),
                entry("d.wav", recording_id="named", speaker_name="someone", **acquisition_fields(consent_record_id="consent-person01")),
            ]
            report = validate_acquisition_entries(rows, root)
            codes = {issue["code"] for issue in report["issues"]}
            self.assertIn("invalid_consent_record", codes)
            self.assertIn("consent_withdrawn", codes)
            self.assertIn("raw_identity", codes)
            self.assertEqual(report["usable_recordings"], 0)
            self.assertEqual(report["speech_gate_usable_recordings"], 4)

    def test_existing_silence_check_still_rejects(self):
        with self._dir() as raw:
            root = Path(raw)
            write_pcm(root / "quiet.wav", [0] * 24000)
            row = entry("quiet.wav", recording_id="quiet", **acquisition_fields())
            speech = validate_speech_entries([dict(row)], root)
            report = validate_acquisition_entries([row], root)
            self.assertIn("silence", {issue["code"] for issue in speech["issues"]})
            self.assertIn("silence", {issue["code"] for issue in report["issues"]})
            self.assertEqual(report["usable_recordings"], 0)

    def _dir(self):
        import tempfile
        return tempfile.TemporaryDirectory()


if __name__ == "__main__":
    unittest.main()
