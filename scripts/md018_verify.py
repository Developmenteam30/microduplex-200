"""MD-018 evidence check. Does not lift the hold and does not train Candidate C."""

from __future__ import annotations

import hashlib
import json
import sys
import wave
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.candidate_c_config import configuration_hash, load_config  # noqa: E402
from microduplex.md011_experimental import ExperimentalDialogue, package_bytes, weight_bytes  # noqa: E402
from microduplex.md011_experimental import CANDIDATE_C  # noqa: E402
from microduplex.project_gate import project_status  # noqa: E402
from microduplex.train_manifest import inventory  # noqa: E402
from microduplex.training_gate import evaluate  # noqa: E402

EXPECTED_CONFIG = "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220"
EXPECTED = {
    "dialogue_d1.py": "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa",
    "encodec_24khz-d7cc33bc.th": "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf",
    "encodec_stream.py": "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953",
}
CHECKPOINT = Path.home() / ".cache/torch/hub/checkpoints/encodec_24khz-d7cc33bc.th"
PACKAGE_LIMIT = 200_000_000


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _wav_probe(root: Path) -> dict:
    folder = root / "datasets" / "processed" / "fleurs"
    samples = []
    if folder.is_dir():
        for path in sorted(folder.rglob("*.wav"))[:3]:
            with wave.open(str(path), "rb") as handle:
                samples.append(
                    {
                        "path": str(path.relative_to(root)),
                        "channels": handle.getnchannels(),
                        "sample_rate": handle.getframerate(),
                        "sample_width_bytes": handle.getsampwidth(),
                        "frames": handle.getnframes(),
                    }
                )
    return {"sampled": len(samples), "files": samples}


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    loaded = load_config(ROOT / "configs" / "candidate_c_training.yaml")
    config_hash = configuration_hash()
    frozen = {
        "microduplex/dialogue_d1.py": _sha(ROOT / "microduplex" / "dialogue_d1.py"),
        "microduplex/encodec_stream.py": _sha(ROOT / "microduplex" / "encodec_stream.py"),
        str(CHECKPOINT): _sha(CHECKPOINT) if CHECKPOINT.is_file() else None,
    }
    frozen_ok = (
        frozen["microduplex/dialogue_d1.py"] == EXPECTED["dialogue_d1.py"]
        and frozen["microduplex/encodec_stream.py"] == EXPECTED["encodec_stream.py"]
        and frozen[str(CHECKPOINT)] == EXPECTED["encodec_24khz-d7cc33bc.th"]
        and config_hash == loaded["configuration_sha256"] == EXPECTED_CONFIG
    )
    if not frozen_ok:
        raise SystemExit("frozen asset or configuration hash does not match the recorded value")
    model = ExperimentalDialogue(CANDIDATE_C)
    packaged = package_bytes(weight_bytes(model))
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != 3_982_720 or packaged["total_bytes"] != 109_102_409:
        raise SystemExit("Candidate C parameter or package count changed")
    data = inventory(ROOT)
    train_seconds = sum(data["fleurs_train"]["duration_seconds"].values())
    eval_seconds = sum(data["fleurs_eval"]["duration_seconds"].values())
    status = project_status()
    gate = evaluate(ROOT)
    consent = json.loads((ROOT / "datasets" / "collection" / "consent_review.json").read_text(encoding="utf-8"))
    reports = ROOT / "reports"
    unknowns = [
        "No legal-approval file, date, approving body, or signature is stored.",
        "The project owner's name is not in the MD-018 instruction.",
        "FLEURS speaker count is not in the local manifest.",
        "Whether CC-BY-4.0 audio alone, without FLoRes text, is accepted for a token experiment is undecided.",
    ]
    (reports / "md018_project_status.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "instruction_received": "2026-12-07T13:44:00+05:30",
                "requested_decision": "reactivate",
                "previous_state": "PROJECT_HOLD",
                "requested_state": "PROJECT_ACTIVE",
                "stored_status": status["status"],
                "stored_status_changed": False,
                "signature": "pending",
                "responsible_authority": None,
                "reason": (
                    "The owner instruction is recorded. PROJECT_ACTIVE is not an allowed stored state. "
                    "project_status() still derives PROJECT_HOLD because the blocker register has no evidence."
                ),
                "unknowns": unknowns[:2],
                "evidence": ["docs/MD003A5_PROJECT_HOLD.md", "docs/MD003A5_BLOCKER_REGISTER.md"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md018_legal_approval_status.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "independently_verified": False,
                "approval_reference": None,
                "approval_date": None,
                "approving_body": None,
                "document_path": None,
                "document_sha256": None,
                "stored_consent_version": consent["consent_version"],
                "stored_consent_approved": consent["approved"],
                "legal_review_completed": consent["legal_review_completed"],
                "proposed_consent": "md015-consent-draft-0",
                "proposed_consent_is_approval": False,
                "coverage": {
                    "two_channel_recording": "not_in_evidence",
                    "hindi_english_hinglish": "not_in_evidence",
                    "commercial_companion_training": "not_in_evidence",
                    "transcription_and_diarization": "not_in_evidence",
                    "overlap_interruption_backchannel": "not_in_evidence",
                    "checkpoints": "not_in_evidence",
                    "evaluation": "not_in_evidence",
                    "commercial_distribution": "not_in_evidence",
                    "retention_and_deletion": "not_in_evidence",
                    "withdrawal": "not_in_evidence",
                    "derived_datasets_and_trained_models": "not_in_evidence",
                    "international_processing": "not_in_evidence",
                },
                "requested_location": "Place the approval document in the repository, or name its path. A statement that approval happened is not the document.",
                "unknowns": unknowns[:1],
                "evidence": [
                    "datasets/collection/consent_review.json",
                    "docs/MD015_REVISED_CONSENT_DRAFT.md",
                    "docs/MD015_APPROVAL_MATRIX.md",
                    "reports/md003a4_approval_status.json",
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md018_dataset_audit.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "downloaded": False,
                "datasets_modified": False,
                "fleurs": {
                    "location": "datasets/external/fleurs/manifest.jsonl and eval_manifest.jsonl",
                    "processed_wavs": data["processed_wavs"],
                    "train_rows": data["fleurs_train"]["rows"],
                    "eval_rows": data["fleurs_eval"]["rows"],
                    "train_duration_seconds": data["fleurs_train"]["duration_seconds"],
                    "eval_duration_seconds": data["fleurs_eval"]["duration_seconds"],
                    "usable_seconds": round(train_seconds + eval_seconds, 3),
                    "usable_hours": (train_seconds + eval_seconds) / 3600.0,
                    "hinglish_rows": data["fleurs_train"]["hinglish_rows"] + data["fleurs_eval"]["hinglish_rows"],
                    "wav_probe": _wav_probe(ROOT),
                    "speaker_count": None,
                    "licence_record": "datasets/external/fleurs/LICENCE_RECORD.txt",
                    "status": "LICENCE_REVIEW_REQUIRED",
                    "duplex_suitability": "NOT_SUITABLE",
                    "reason": "CC-BY-4.0 is recorded for the FLEURS card and has not been accepted by this project. The audio is read speech, one channel, with no conversational labels.",
                },
                "hinglish_conversational": {"status": "NOT_PRESENT", "hours": 0},
                "two_channel_conversations": {"status": "NOT_PRESENT", "hours": 0, "rows": 0},
                "event_labels": {"overlap": 0, "interruption": 0, "backchannel": 0},
                "unknowns": unknowns[2:],
                "evidence": ["microduplex/train_manifest.py", "datasets/external/fleurs/LICENCE_RECORD.txt"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md018_gate_assessment.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "decision": gate["decision"],
                "gates_passed": [row["id"] for row in gate["gates"] if row["passed"]],
                "gates": gate["gates"],
                "owner_instruction_does_not_pass_a_gate": True,
                "historical_reports_modified": False,
                "unknowns": ["G7 stays unpassed. No approved design waives the teacher."],
                "evidence": ["microduplex/training_gate.py", "docs/MD015_TRAINING_AUTHORIZATION_GATES.md"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md018_first_experiment.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "selected_experiment": None,
                "executed": False,
                "candidate_c_optimizer_steps": 0,
                "experiments": {
                    "A_audio_tokens": {"eligible_now": False, "blocker": "FLEURS is LICENCE_REVIEW_REQUIRED and dataset acceptance is off"},
                    "B_speech_generation": {"eligible_now": False, "blocker": "No approved generation corpus and no accepted licence"},
                    "C_conversational_duplex": {"eligible_now": False, "blocker": "Two-channel conversational hours are 0"},
                },
                "compute_source": "reports/md017_compute_estimates.json",
                "local_m1_production_training_claimed": False,
                "gpu_launched": False,
                "unknowns": ["No new timing run was made. MD-017 remains an extrapolation from one batch-1 backward."],
                "evidence": ["docs/MD017_TRAINING_STRATEGY.md", "reports/md017_compute_estimates.json"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md018_final_verdict.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "verdict": "LEGAL_APPROVAL_EVIDENCE_MISSING",
                "project_status": status["status"],
                "legal_approval_status": "NOT_VERIFIED",
                "dataset_authorization_status": "NONE_APPROVED",
                "training_authorized": False,
                "selected_experiment": None,
                "candidate_c_training_executed": False,
                "candidate_c_optimizer_steps": 0,
                "recruitment_enabled": False,
                "external_dataset_downloads_enabled": False,
                "configuration_sha256": config_hash,
                "parameters": parameters,
                "package_bytes": packaged["total_bytes"],
                "package_budget_remaining_bytes": PACKAGE_LIMIT - packaged["total_bytes"],
                "outstanding_gates": [row["id"] for row in gate["gates"]],
                "next_human_decisions": [
                    "Provide the legal approval document path, date, body, scope, and hash.",
                    "Name the data controller, participant contact, withdrawal contact, and retention terms.",
                    "Decide whether local FLEURS audio may be used for a limited token experiment.",
                    "Issue a written G9 authorization only after G1 through G8 have evidence.",
                ],
                "unknowns": unknowns,
                "evidence": [
                    "datasets/collection/consent_review.json",
                    "docs/MD003A5_PROJECT_HOLD.md",
                    "docs/MD015_APPROVAL_MATRIX.md",
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("LEGAL_APPROVAL_EVIDENCE_MISSING", config_hash, parameters, packaged["total_bytes"])
    print("usable_seconds", round(train_seconds + eval_seconds, 3), "wavs", data["processed_wavs"], "status", status["status"])


if __name__ == "__main__":
    main()
