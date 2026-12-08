import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.external_approval import document_sha256  # noqa: E402
from microduplex.project_gate import (  # noqa: E402
    STATED_DRAFT_SHA256,
    STATUSES,
    evaluate_transition,
    operation_allowed,
    project_status,
)


def _evidence(digest: str, **overrides) -> dict:
    payload = {
        "data_controller": "fixture-controller-not-recorded",
        "participant_contact": "fixture-participant-contact",
        "withdrawal_contact": "fixture-withdrawal-contact",
        "retention_period": "fixture-retention",
        "deletion_terms": "fixture-deletion",
        "submitted": True,
        "submission_reference": "fixture-submission-not-recorded",
        "reviewer": "fixture-reviewer-not-recorded",
        "reviewer_authority": "fixture-authority-not-recorded",
        "decision": "approved",
        "evidence_reference": "fixture-evidence-not-recorded",
        "evidence_exists": True,
        "approved_version": "md003a2-draft-1",
        "approved_sha256": digest,
        "document_sha256": digest,
        "conditions_satisfied": True,
    }
    payload.update(overrides)
    return payload


def _corpus() -> dict:
    return {
        "usable_recordings": 1,
        "consent_valid": True,
        "speech_validation_passed": True,
        "splits_valid": True,
        "speaker_leakage_passing": True,
    }


class ProjectHoldTests(unittest.TestCase):
    def test_repository_is_active_and_the_participant_gates_stay_closed(self):
        status = project_status()
        self.assertEqual(status["status"], "PROJECT_ACTIVE")
        self.assertFalse(status["project_hold"])
        self.assertFalse(status["recruitment_allowed"])
        self.assertFalse(status["training_allowed"])
        self.assertEqual(status["draft_document_sha256"], document_sha256())
        self.assertEqual(status["draft_document_sha256"], STATED_DRAFT_SHA256)
        self.assertTrue(status["draft_hash_matches_stated"])
        self.assertIsNone(status["approved_document_sha256"])
        self.assertEqual(status["manual_status_ignored"], "not_submitted")
        self.assertTrue(all(item["status"] == "open" and item["complete"] is False for item in status["blockers"]))
        event = status["evidence_log"][0]
        self.assertEqual(event["event_type"], "project_hold_removed")
        self.assertEqual(event["status_before"], "PROJECT_HOLD")
        self.assertEqual(event["status_after"], "PROJECT_ACTIVE")
        self.assertEqual(event["evidence_reference"], "docs/MD019_PROJECT_REACTIVATION_DECISION.md")
        self.assertNotIn("approval", event["event_type"])

    def test_missing_requirements_block_the_transition(self):
        digest = document_sha256()
        cases = [
            _evidence(digest, data_controller=None),
            _evidence(digest, participant_contact=None, withdrawal_contact=None),
            _evidence(digest, retention_period=None, deletion_terms=None),
            _evidence(digest, submitted=False, submission_reference=None),
            _evidence(digest, evidence_exists=False, evidence_reference=None),
            _evidence(digest, approved_sha256="0" * 64, document_sha256="0" * 64),
            _evidence(digest, manual_status=True),
            _evidence(digest, checklist_only=True),
            _evidence(digest, hash_only=True),
        ]
        for evidence in cases:
            result = evaluate_transition("PROJECT_HOLD", "APPROVED", evidence, digest)
            self.assertFalse(result["accepted"], evidence)
            self.assertFalse(result["recruitment_allowed"])
            self.assertFalse(result["training_allowed"])

    def test_operations_stay_blocked_and_unknown_transitions_fail(self):
        for operation in ("recruitment", "recording_ingestion", "dataset_acceptance", "md003b_training"):
            self.assertFalse(operation_allowed(operation))
        digest = document_sha256()
        self.assertFalse(evaluate_transition("PROJECT_HOLD", "RECRUITING", _evidence(digest), digest)["accepted"])
        self.assertFalse(evaluate_transition("APPROVED", "PROJECT_HOLD", _evidence(digest), digest)["accepted"])
        self.assertTrue("PROJECT_HOLD" in STATUSES)

    def test_future_transition_opens_only_with_complete_evidence(self):
        digest = document_sha256()
        approved = evaluate_transition("PROJECT_HOLD", "APPROVED", _evidence(digest), digest, corpus=None)
        self.assertTrue(approved["accepted"])
        self.assertTrue(approved["recruitment_allowed"])
        self.assertFalse(approved["training_allowed"])
        self.assertIn("no_real_recordings", approved["training_gaps"])
        trained = evaluate_transition("PROJECT_HOLD", "APPROVED", _evidence(digest), digest, corpus=_corpus())
        self.assertTrue(trained["training_allowed"])
        self.assertEqual(project_status()["status"], "PROJECT_ACTIVE")
        self.assertFalse(operation_allowed("recruitment"))
        self.assertFalse(operation_allowed("md003b_training"))


if __name__ == "__main__":
    unittest.main()
