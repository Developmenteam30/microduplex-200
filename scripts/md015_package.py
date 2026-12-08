"""Write the MD-015 review reports. Does not edit the hold or the consent record."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.md015_package import (  # noqa: E402
    PACKAGE_VERSION,
    PROPOSED_CONSENT,
    STORED_CONSENT,
    VERDICT,
    LICENSING,
    approval_rows,
    gate_rows,
)

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    hold = (ROOT / "docs" / "MD003A5_PROJECT_HOLD.md").read_text(encoding="utf-8")
    consent = json.loads((ROOT / "datasets" / "collection" / "consent_review.json").read_text(encoding="utf-8"))
    if "PROJECT_HOLD" not in hold or consent.get("approved") is not False:
        raise SystemExit("refusing to write a package over a changed hold or an approved consent")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dialogue = _sha(ROOT / "microduplex" / "dialogue_d1.py")
    adapter = _sha(ROOT / "microduplex" / "encodec_stream.py")
    encodec = _sha(CHECKPOINT)
    config = (ROOT / "configs" / "candidate_c_training.yaml").read_text(encoding="utf-8")
    reports = ROOT / "reports"
    governance = {
        "stamp_utc": stamp,
        "package_version": PACKAGE_VERSION,
        "project_status": "PROJECT_HOLD",
        "hold_modified": False,
        "training_status": "TRAINING_BLOCKED",
        "training_authorized": False,
        "recruitment_authorized": False,
        "downloads_authorized": False,
        "option_selected": None,
        "stored_consent": STORED_CONSENT,
        "stored_consent_scope": "md003_codec_research",
        "stored_consent_approved": False,
        "proposed_consent": PROPOSED_CONSENT,
        "proposed_consent_approved": False,
    }
    consent_status = {
        "stamp_utc": stamp,
        "stored_version": STORED_CONSENT,
        "stored_approved": consent.get("approved"),
        "proposed_version": PROPOSED_CONSENT,
        "proposed_document": "docs/MD015_REVISED_CONSENT_DRAFT.md",
        "proposed_approved": False,
        "legal_compliance_claimed": False,
        "signatures": None,
        "data_controller": None,
        "retention_period": None,
        "jurisdiction": None,
        "legal_basis": None,
    }
    licensing = {
        "stamp_utc": stamp,
        "letters_sent": False,
        "statuses_upgraded": False,
        "datasets": list(LICENSING),
    }
    matrix = {"stamp_utc": stamp, "approvals": approval_rows()}
    verdict = {
        "stamp_utc": stamp,
        "verdict": VERDICT,
        "reason": (
            "The review package is written for a human and legal reading. "
            "PROJECT_HOLD is unchanged. Consent md003a2-draft-1 stays unapproved. "
            "The proposed text md015-consent-draft-0 is not an approval. "
            "No option was selected. No dataset status was raised. Training and recruitment stay off."
        ),
        "project_status": "PROJECT_HOLD",
        "training_authorized": False,
        "recruitment_authorized": False,
        "downloads_authorized": False,
        "option_selected": None,
        "gates": gate_rows(),
        "frozen_dialogue_sha256": dialogue,
        "frozen_adapter_sha256": adapter,
        "frozen_encodec_sha256": encodec,
        "candidate_c_configuration_sha256": "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220",
        "config_hash_present": "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220" in config,
    }
    if dialogue != "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa":
        raise SystemExit("dialogue hash")
    if adapter != "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953":
        raise SystemExit("adapter hash")
    if encodec != "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf":
        raise SystemExit("encodec hash")
    if not verdict["config_hash_present"]:
        raise SystemExit("candidate C hash")
    (reports / "md015_governance_status.json").write_text(json.dumps(governance, indent=2) + "\n", encoding="utf-8")
    (reports / "md015_consent_status.json").write_text(json.dumps(consent_status, indent=2) + "\n", encoding="utf-8")
    (reports / "md015_licensing_status.json").write_text(json.dumps(licensing, indent=2) + "\n", encoding="utf-8")
    (reports / "md015_approval_matrix.json").write_text(json.dumps(matrix, indent=2) + "\n", encoding="utf-8")
    (reports / "md015_final_verdict.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(VERDICT)


if __name__ == "__main__":
    main()
