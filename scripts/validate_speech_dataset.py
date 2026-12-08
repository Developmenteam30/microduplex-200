#!/usr/bin/env python3
"""Validate a consented speech manifest. Does not train and does not invent rows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.speech_dataset import load_directory, validate_speech_entries  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="MD-003A speech dataset validation")
    parser.add_argument("--manifest", type=Path, help="JSON or JSONL manifest. Omit when none exists.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    entries = load_directory(args.manifest, args.root)
    report = validate_speech_entries(entries, args.root)
    dataset_root = args.root / "datasets"
    audio_files = []
    if dataset_root.is_dir():
        audio_files = [path for path in dataset_root.rglob("*") if path.suffix.lower() in {".wav", ".flac", ".mp3"} and path.is_file()]
    report["manifest"] = str(args.manifest) if args.manifest else None
    report["audio_file_count"] = len(audio_files)
    report["dataset_file_count"] = len(audio_files)
    report["notes"] = [
        "No consented speech manifest is in datasets/manifests.",
        "The 90-minute figure is the pilot target, not collected audio.",
        "C1 noise-training loss is not used as speech-quality evidence.",
    ]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"usable_recordings": report["usable_recordings"], "usable_minutes": report["usable_minutes"], "ready_for_md003b": report["ready_for_md003b"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
