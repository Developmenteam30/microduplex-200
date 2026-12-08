"""MD-014 inventory and governance snapshot. No download and no recruitment."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.md014_register import REGISTER  # noqa: E402
from microduplex.train_manifest import inventory  # noqa: E402

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
EXPECTED = {
    "dialogue": "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa",
    "adapter": "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953",
    "encodec": "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf",
    "candidate_c": "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220",
    "consent_draft": "9cfaed1f03f1ceeccdbd96cb3fa7fc015753eda66b06813b38f3be779f94e581",
}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hours(blob: dict) -> float:
    return sum(float(value) for value in blob.get("duration_seconds", {}).values())


def main() -> None:
    data = inventory(ROOT)
    train_seconds = _hours(data["fleurs_train"])
    eval_seconds = _hours(data["fleurs_eval"])
    total_seconds = train_seconds + eval_seconds
    processed = ROOT / "datasets" / "processed" / "fleurs"
    wavs = sum(1 for _ in processed.rglob("*.wav")) if processed.is_dir() else 0
    collection = json.loads((ROOT / "datasets" / "collection" / "manifest_template.json").read_text(encoding="utf-8"))
    consent = json.loads((ROOT / "datasets" / "collection" / "consent_review.json").read_text(encoding="utf-8"))
    hold = (ROOT / "docs" / "MD003A5_PROJECT_HOLD.md").read_text(encoding="utf-8")
    draft_hash = _sha(ROOT / "datasets" / "collection" / "recording_consent_template.md")
    config_text = (ROOT / "configs" / "candidate_c_training.yaml").read_text(encoding="utf-8")
    config_hash = config_text.split("configuration_sha256:")[-1].strip()
    local = {
        "stamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "downloaded_this_milestone": False,
        "datasets": [
            {
                "id": "fleurs-local",
                "classification": "READ_SPEECH",
                "rows_train": data["fleurs_train"]["rows"],
                "rows_eval": data["fleurs_eval"]["rows"],
                "usable_seconds": total_seconds,
                "usable_hours": total_seconds / 3600.0,
                "hinglish_rows": data["fleurs_train"]["hinglish_rows"] + data["fleurs_eval"]["hinglish_rows"],
                "processed_wavs": wavs,
                "conversational_rows": 0,
                "channels": 1,
                "approved_for_conversational_training": False,
            },
            {
                "id": "librispeech-en",
                "classification": "READ_SPEECH",
                "present": False,
                "marker": "datasets/external/librispeech/en/NOT_DOWNLOADED.txt",
                "approved_for_conversational_training": False,
            },
            {
                "id": "collection-recordings",
                "classification": "UNKNOWN",
                "recordings": len(collection.get("recordings") or []),
                "approved_for_conversational_training": False,
            },
        ],
        "conversational_two_channel_seconds": 0,
        "overlap_annotations": 0,
        "interruption_annotations": 0,
        "backchannel_annotations": 0,
        "hinglish_conversational_rows": 0,
    }
    governance = {
        "stamp_utc": local["stamp_utc"],
        "project_status": "PROJECT_HOLD" if "PROJECT_HOLD" in hold else "UNKNOWN",
        "hold_modified": False,
        "recruitment_started": data["recruitment_started"],
        "consent_version": consent.get("consent_version"),
        "consent_approved": consent.get("approved"),
        "legal_review_completed": consent.get("legal_review_completed"),
        "draft_sha256": draft_hash,
        "draft_sha256_matches_hold_record": draft_hash == EXPECTED["consent_draft"],
        "permitted_use_in_draft": "md003_codec_research",
        "candidate_c_training_disclosed": False,
        "legal_compliance_claimed": False,
        "checklist": [
            {"item": "consent_version", "state": "draft_present_unapproved"},
            {"item": "data_controller", "state": "missing"},
            {"item": "participant_contact", "state": "missing"},
            {"item": "purpose_of_collection", "state": "codec_research_only"},
            {"item": "commercial_ai_training_disclosure", "state": "missing"},
            {"item": "voice_recording_disclosure", "state": "draft_only"},
            {"item": "storage_and_security", "state": "missing"},
            {"item": "retention_period", "state": "missing"},
            {"item": "withdrawal_procedure", "state": "draft_only"},
            {"item": "deletion_process", "state": "draft_only"},
            {"item": "third_party_access", "state": "incomplete"},
            {"item": "international_processing", "state": "missing"},
            {"item": "derived_training_artefacts", "state": "missing"},
            {"item": "model_checkpoint_implications", "state": "missing"},
            {"item": "participant_rights", "state": "draft_only"},
            {"item": "approval_signoff", "state": "missing"},
        ],
    }
    quality = {
        "stamp_utc": local["stamp_utc"],
        "original_audio_modified": False,
        "conversational_files_checked": 0,
        "conversational_files_passed": 0,
        "checks_implemented": [
            "duration",
            "empty",
            "clipping",
            "silence",
            "channel_separation",
            "sample_rate",
            "corrupt",
            "duplicate_ids",
            "timestamp_order",
            "speaker_consistency",
            "language",
            "manifest_completeness",
            "provenance",
            "consent_reference",
            "split_leakage",
        ],
        "note": "No local conversational recording was submitted to the checker.",
    }
    teacher = {
        "stamp_utc": local["stamp_utc"],
        "teacher_downloaded": False,
        "teacher_executed": False,
        "approved_teacher": None,
        "hard_targets": "frozen EnCodec ids of a 24000 Hz waveform",
        "mimi_ids_accepted": False,
        "status": "UNAVAILABLE",
    }
    approved = [row["dataset_id"] for row in REGISTER if row["status"] == "APPROVED_FOR_REVIEW" or row["approved_for_training"]]
    assets_ok = (
        _sha(ROOT / "microduplex" / "dialogue_d1.py") == EXPECTED["dialogue"]
        and _sha(ROOT / "microduplex" / "encodec_stream.py") == EXPECTED["adapter"]
        and _sha(CHECKPOINT) == EXPECTED["encodec"]
        and config_hash == EXPECTED["candidate_c"]
    )
    verdict = "GOVERNANCE_BLOCKED"
    reason = (
        "The project hold is PROJECT_HOLD, consent draft md003a2-draft-1 is unapproved, and recruitment has not started. "
        "The draft permits only md003_codec_research. Local conversational two-channel seconds are 0. "
        "No public dataset in this register is approved for training. This does not authorize collection or training."
    )
    reports = ROOT / "reports"
    (reports / "md014_local_dataset_inventory.json").write_text(json.dumps(local, indent=2) + "\n", encoding="utf-8")
    (reports / "md014_public_dataset_register.json").write_text(
        json.dumps({"stamp_utc": local["stamp_utc"], "downloaded": False, "approved_for_training": approved, "datasets": REGISTER}, indent=2) + "\n",
        encoding="utf-8",
    )
    (reports / "md014_consent_governance_status.json").write_text(json.dumps(governance, indent=2) + "\n", encoding="utf-8")
    (reports / "md014_annotation_readiness.json").write_text(
        json.dumps(
            {
                "stamp_utc": local["stamp_utc"],
                "annotated_conversations": 0,
                "event_types_specified": [
                    "SPEECH",
                    "SILENCE",
                    "BACKCHANNEL",
                    "INTERRUPTION",
                    "OVERLAP",
                    "LAUGHTER",
                    "NON_SPEECH_VOCALIZATION",
                ],
                "labels_created_from_assumptions": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md014_data_quality_status.json").write_text(json.dumps(quality, indent=2) + "\n", encoding="utf-8")
    (reports / "md014_teacher_dependency_status.json").write_text(json.dumps(teacher, indent=2) + "\n", encoding="utf-8")
    (reports / "md014_final_verdict.json").write_text(
        json.dumps(
            {
                "stamp_utc": local["stamp_utc"],
                "verdict": verdict,
                "reason": reason,
                "training_authorized": False,
                "recruitment_authorized": False,
                "datasets_downloaded": False,
                "frozen_assets_ok": assets_ok,
                "candidate_c_configuration_sha256": config_hash,
                "usable_read_speech_seconds": total_seconds,
                "conversational_two_channel_seconds": 0,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if not assets_ok or abs(total_seconds - 53640.953) > 0.01:
        raise SystemExit(f"inventory mismatch {total_seconds} assets={assets_ok}")
    print(verdict, round(total_seconds, 3))


if __name__ == "__main__":
    main()
