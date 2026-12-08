#!/usr/bin/env python3
"""Record MD-003A4 approval status. Does not submit or approve the consent draft."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.external_approval import repository_approval_status  # noqa: E402


def main() -> int:
    report = repository_approval_status()
    audio_files = [
        path for path in (ROOT / "datasets").rglob("*")
        if path.is_file() and path.suffix.lower() in {".wav", ".flac", ".mp3"}
    ]
    manifest_rows = []
    manifest_dir = ROOT / "datasets" / "manifests"
    if manifest_dir.is_dir():
        for pattern in ("*.json", "*.jsonl"):
            manifest_rows.extend(manifest_dir.glob(pattern))
    report["dataset_file_count"] = len(audio_files)
    report["corpus_manifest_rows"] = len(manifest_rows)
    report["usable_recordings"] = 0 if not audio_files and not manifest_rows else None
    report["usable_minutes"] = 0.0 if report["usable_recordings"] == 0 else None
    if report["usable_recordings"] != 0:
        raise SystemExit("Refusing to describe a non-empty corpus as empty.")
    if report["approved"] or report["recruitment_allowed"] or report["reviewer"] is not None:
        raise SystemExit("Refusing to write an approval that this command did not receive.")
    destination = ROOT / "reports" / "md003a4_approval_status.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "approved": report["approved"],
        "recruitment_allowed": report["recruitment_allowed"],
        "draft_document_sha256": report["draft_document_sha256"],
        "usable_recordings": report["usable_recordings"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
