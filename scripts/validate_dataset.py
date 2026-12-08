#!/usr/bin/env python3
"""Validate a conversation manifest. Missing audio is reported, not created."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.manifest import load_manifest, validate_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a MicroDuplex conversation manifest.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--expected-sample-rate", type=int, default=24000)
    args = parser.parse_args()
    entries = load_manifest(args.manifest)
    report = validate_manifest(entries, args.root, expected_sample_rate=args.expected_sample_rate)
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
