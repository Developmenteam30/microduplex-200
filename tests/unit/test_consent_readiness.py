import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.acquisition import CONSENT_VERSION, validate_acquisition_entries  # noqa: E402
from microduplex.consent_review import current_review_gate, evaluate_review, load_review  # noqa: E402
from microduplex.speech_dataset import speaker_hash  # noqa: E402
from microduplex.withdrawal import apply_withdrawal, quarantine_files, recordings_for_speaker  # noqa: E402
from tests.unit.test_acquisition import acquisition_fields  # noqa: E402
from tests.unit.test_speech_dataset import entry, speech_samples, write_pcm  # noqa: E402


class ConsentReadinessTests(unittest.TestCase):
    def test_repository_review_is_unapproved(self):
        review = load_review()
        gate = current_review_gate()
        self.assertEqual(review["consent_version"], CONSENT_VERSION)
        self.assertEqual(review["consent_version"], "md003a2-draft-1")
        self.assertFalse(review["legal_review_completed"])
        self.assertIsNone(review["reviewer"])
        self.assertIsNone(review["approval_evidence"])
        self.assertFalse(review["checklist_is_legal_approval"])
        self.assertTrue(all(item["reviewer_accepted"] is False for item in review["checklist"]))
        self.assertTrue(gate["acquisition_blocked"])
        self.assertFalse(gate["approved"])
        self.assertFalse(gate["checklist_is_legal_approval"])

    def test_a_completed_checklist_without_evidence_is_still_blocked(self):
        review = load_review()
        review["approved"] = True
        review["legal_review_completed"] = True
        review["reviewer"] = "named-reviewer"
        for item in review["checklist"]:
            item["reviewer_accepted"] = True
        gate = evaluate_review(review, evidence_exists=False)
        self.assertTrue(gate["acquisition_blocked"])
        self.assertIn("approval_evidence_missing", gate["block_reasons"])
        review["checklist_is_legal_approval"] = True
        flagged = evaluate_review(review, evidence_exists=True)
        self.assertIn("checklist_cannot_count_as_approval", flagged["block_reasons"])

    def test_version_scope_and_missing_consent_id_are_rejected(self):
        with self._dir() as raw:
            root = Path(raw)
            write_pcm(root / "a.wav", speech_samples(mark=41))
            write_pcm(root / "b.wav", speech_samples(mark=42))
            write_pcm(root / "c.wav", speech_samples(mark=43))
            write_pcm(root / "d.wav", speech_samples(mark=44))
            rows = [
                entry("a.wav", recording_id="version", **acquisition_fields(consent_version="md003a2-draft-0")),
                entry("b.wav", recording_id="scope", **acquisition_fields(permitted_use=["public_release"])),
                entry("c.wav", recording_id="missing-id", **acquisition_fields(consent_record_id=None)),
                entry("d.wav", recording_id="missing-time", **acquisition_fields(consent_timestamp=None)),
            ]
            report = validate_acquisition_entries(rows, root)
            codes = {issue["code"] for issue in report["issues"]}
            self.assertIn("consent_version_mismatch", codes)
            self.assertIn("permitted_use_mismatch", codes)
            self.assertIn("invalid_consent_record", codes)
            self.assertIn("invalid_consent_timestamp", codes)
            self.assertEqual(report["usable_recordings"], 0)
            self.assertTrue(report["acquisition_blocked"])
            self.assertFalse(report["document_approved"])

    def test_withdrawn_and_unapproved_consent_status_are_excluded(self):
        with self._dir() as raw:
            root = Path(raw)
            write_pcm(root / "a.wav", speech_samples(mark=51))
            write_pcm(root / "b.wav", speech_samples(mark=52))
            rows = [
                entry("a.wav", recording_id="withdrawn", **acquisition_fields(withdrawal_status="withdrawn")),
                entry("b.wav", recording_id="pending", consent_status="pending", **acquisition_fields()),
            ]
            report = validate_acquisition_entries(rows, root)
            codes = {issue["code"] for issue in report["issues"]}
            self.assertIn("consent_withdrawn", codes)
            self.assertIn("consent_not_approved", codes)
            self.assertEqual(report["usable_recordings"], 0)
            self.assertFalse(report["legal_review_completed"])

    def test_withdrawal_excludes_every_recording_for_that_speaker_hash(self):
        with self._dir() as raw:
            root = Path(raw)
            write_pcm(root / "one.wav", speech_samples(mark=61))
            write_pcm(root / "two.wav", speech_samples(mark=62))
            write_pcm(root / "other.wav", speech_samples(mark=63))
            target = speaker_hash("pseudonym-target")
            other = speaker_hash("pseudonym-other")
            rows = [
                entry("one.wav", recording_id="one", speaker_hash=target, **acquisition_fields()),
                entry("two.wav", recording_id="two", speaker_hash=target, **acquisition_fields(consent_record_id="consent-second01")),
                entry("other.wav", recording_id="other", speaker_hash=other, **acquisition_fields(consent_record_id="consent-other001")),
            ]
            associated = recordings_for_speaker(rows, target)
            self.assertEqual(sorted(row["recording_id"] for row in associated), ["one", "two"])
            updated, audit = apply_withdrawal(rows, target, "2026-12-02T12:30:00Z")
            self.assertEqual(audit["recording_ids"], ["one", "two"])
            self.assertFalse(audit["personal_data_included"])
            self.assertFalse(audit["model_influence_reversed"])
            self.assertNotIn("speaker_name", audit)
            report = validate_acquisition_entries(updated, root)
            usable_ids = []
            blocked = {issue["recording_id"] for issue in report["issues"]}
            for row in updated:
                if row["recording_id"] not in blocked:
                    usable_ids.append(row["recording_id"])
            self.assertEqual(usable_ids, ["other"])
            self.assertEqual(report["usable_recordings"], 1)
            moved = quarantine_files(updated, root, root / "quarantine")
            self.assertEqual(len(moved), 2)
            self.assertFalse((root / "one.wav").exists())
            self.assertTrue((root / "other.wav").exists())

    def test_stereo_channel_hash_associates_the_recording(self):
        with self._dir() as raw:
            root = Path(raw)
            samples = speech_samples(mark=71)
            write_pcm(root / "pair.wav", samples + samples, channels=2)
            guest = speaker_hash("pseudonym-guest")
            row = entry(
                "pair.wav",
                recording_id="pair",
                speaker_hash=None,
                speaker_a_hash=speaker_hash("pseudonym-host"),
                speaker_b_hash=guest,
                **acquisition_fields(),
            )
            self.assertEqual([item["recording_id"] for item in recordings_for_speaker([row], guest)], ["pair"])

    def _dir(self):
        import tempfile
        return tempfile.TemporaryDirectory()


if __name__ == "__main__":
    unittest.main()
