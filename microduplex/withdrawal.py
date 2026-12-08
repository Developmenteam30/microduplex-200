"""Withdrawal marking for a pseudonymous speaker hash.

The audit stores hashes and recording ids. It does not store a name.
Quarantine does not undo a model that was already trained.
"""

from __future__ import annotations

from pathlib import Path


SPEAKER_KEYS = ("speaker_hash", "speaker_a_hash", "speaker_b_hash")
PERSONAL_KEYS = ("speaker_name", "legal_name", "email", "phone", "address", "date_of_birth", "government_id")


def speaker_hashes(entry: dict) -> list[str]:
    found = []
    for key in SPEAKER_KEYS:
        value = entry.get(key)
        if isinstance(value, str) and value:
            found.append(value)
    return found


def recordings_for_speaker(entries: list[dict], speaker_hash: str) -> list[dict]:
    return [entry for entry in entries if speaker_hash in speaker_hashes(entry)]


def apply_withdrawal(entries: list[dict], speaker_hash: str, requested_at: str) -> tuple[list[dict], dict]:
    updated = []
    affected = []
    for entry in entries:
        row = dict(entry)
        if speaker_hash in speaker_hashes(row):
            row["withdrawal_status"] = "withdrawn"
            row["consent_status"] = "withdrawn"
            row["deletion_status"] = "quarantined"
            affected.append(row)
        updated.append(row)
    audit = {
        "action": "withdrawal",
        "speaker_hash": speaker_hash,
        "requested_at": requested_at,
        "recording_ids": [row.get("recording_id") for row in affected],
        "quarantine_paths": [row.get("audio_path") for row in affected],
        "personal_data_included": any(key in audit_row for audit_row in affected for key in PERSONAL_KEYS),
        "model_influence_reversed": False,
        "note": "These takes are excluded from later dataset builds. Removal does not undo a model already trained on them.",
    }
    return updated, audit


def quarantine_files(entries: list[dict], root: Path, quarantine_dir: Path) -> list[str]:
    """Move quarantined audio that stays inside root. Refuses any other path."""
    root = root.resolve()
    quarantine_dir = quarantine_dir.resolve()
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    moved = []
    for entry in entries:
        if entry.get("deletion_status") != "quarantined" or not isinstance(entry.get("audio_path"), str):
            continue
        path = Path(entry["audio_path"])
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if path != root and root not in path.parents:
            raise ValueError(f"Refusing to move a file outside the dataset root: {path}")
        if not path.is_file():
            continue
        target = quarantine_dir / path.name
        path.replace(target)
        entry["audio_path"] = str(target)
        moved.append(str(target))
    return moved
