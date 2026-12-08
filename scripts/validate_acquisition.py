#!/usr/bin/env python3
"""Report MD-003A2 acquisition status. Does not record audio or approve consent."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.acquisition import CONSENT_VERSION, validate_acquisition_entries  # noqa: E402
from microduplex.speech_dataset import load_directory  # noqa: E402


def corpus_entries(root: Path) -> list[dict]:
    manifest_dir = root / "datasets" / "manifests"
    if not manifest_dir.is_dir():
        return []
    entries: list[dict] = []
    for pattern in ("*.json", "*.jsonl"):
        for path in sorted(manifest_dir.glob(pattern)):
            entries.extend(load_directory(path, root))
    return entries


def main() -> int:
    template = ROOT / "datasets" / "collection" / "manifest_template.json"
    template_payload = json.loads(template.read_text(encoding="utf-8"))
    entries = corpus_entries(ROOT)
    report = validate_acquisition_entries(entries, ROOT)
    dataset_root = ROOT / "datasets"
    audio_files = [
        path for path in dataset_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".wav", ".flac", ".mp3"}
    ]
    report.update({
        "acquisition_spec_ready": True,
        "collection_materials_ready": template.is_file(),
        "template_path": str(template.relative_to(ROOT)),
        "template_recording_count": len(template_payload.get("recordings", [])),
        "template_consent_version": template_payload.get("consent_version"),
        "consent_version_matches_template": template_payload.get("consent_version") == CONSENT_VERSION,
        "corpus_manifest_rows": len(entries),
        "audio_file_count": len(audio_files),
        "dataset_file_count": len(audio_files),
        "collection_targets_minutes": {"hindi": 30, "english": 30, "hinglish": 30},
        "legal_review_completed": False,
        "blockers": [
            "Consent text is a draft and has not had the required review.",
            "No participant has been recorded.",
            "No consented manifest rows exist under datasets/manifests.",
            "MD-003B remains blocked until a reviewed corpus passes validation.",
        ],
    })
    destination = ROOT / "reports" / "md003a2_acquisition.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "dataset_file_count": report["dataset_file_count"],
        "usable_recordings": report["usable_recordings"],
        "usable_minutes": report["usable_minutes"],
        "ready_for_md003b": report["ready_for_md003b"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
