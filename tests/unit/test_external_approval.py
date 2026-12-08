import hashlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.consent_review import current_review_gate  # noqa: E402
from microduplex.external_approval import (  # noqa: E402
    CONSENT_PATH,
    document_sha256,
    recruitment_allowed,
    repository_approval_status,
)


def _filled(digest: str) -> dict:
    return {
        "status": "approved",
        "decision": "approved",
        "consent_version": "md003a2-draft-1",
        "approved_document_sha256": digest,
        "reviewer": "fixture-reviewer-not-recorded",
        "reviewer_authority": "fixture-authority-not-recorded",
        "data_controller": "fixture-controller-not-recorded",
        "participant_contact": "fixture-contact-not-recorded",
        "withdrawal_contact": "fixture-withdrawal-not-recorded",
        "retention_period": "fixture-period-not-recorded",
        "deletion_process_defined": True,
        "automatic_approval": False,
    }


class ExternalApprovalTests(unittest.TestCase):
    def test_repository_has_no_submission_or_approval(self):
        status = repository_approval_status()
        digest = hashlib.sha256(CONSENT_PATH.read_bytes()).hexdigest()
        self.assertEqual(status["draft_document_sha256"], digest)
        self.assertEqual(status["status"], "not_submitted")
        self.assertFalse(status["draft_submitted"])
        self.assertFalse(status["review_pending"])
        self.assertFalse(status["changes_requested"])
        self.assertFalse(status["approved"])
        self.assertFalse(status["rejected"])
        self.assertIsNone(status["reviewer"])
        self.assertIsNone(status["data_controller"])
        self.assertIsNone(status["participant_contact"])
        self.assertIsNone(status["withdrawal_contact"])
        self.assertIsNone(status["retention_period"])
        self.assertIsNone(status["approved_document_sha256"])
        self.assertFalse(status["recruitment_allowed"])
        self.assertFalse(status["milestone_complete"])
        self.assertFalse(status["checklist_is_approval"])
        self.assertTrue(status["version_text_present"])
        self.assertFalse(current_review_gate()["approved"])

    def test_placeholder_hash_mismatch_and_pending_gate_cannot_open_recruitment(self):
        digest = document_sha256()
        filled = _filled(digest)
        self.assertFalse(recruitment_allowed(filled, document_sha256=digest, evidence_exists=True, review_gate_approved=False))
        filled["reviewer"] = "placeholder"
        self.assertFalse(recruitment_allowed(filled, document_sha256=digest, evidence_exists=True, review_gate_approved=True))
        filled = _filled(digest)
        filled["approved_document_sha256"] = "0" * 64
        self.assertFalse(recruitment_allowed(filled, document_sha256=digest, evidence_exists=True, review_gate_approved=True))
        filled = _filled(digest)
        filled["automatic_approval"] = True
        self.assertFalse(recruitment_allowed(filled, document_sha256=digest, evidence_exists=True, review_gate_approved=True))
        filled = _filled(digest)
        filled["retention_period"] = None
        self.assertFalse(recruitment_allowed(filled, document_sha256=digest, evidence_exists=True, review_gate_approved=True))
        for state in ("not_submitted", "draft_submitted", "review_pending", "changes_requested", "rejected"):
            pending = _filled(digest)
            pending["status"] = state
            pending["decision"] = state
            self.assertFalse(recruitment_allowed(pending, document_sha256=digest, evidence_exists=True, review_gate_approved=True))


if __name__ == "__main__":
    unittest.main()
