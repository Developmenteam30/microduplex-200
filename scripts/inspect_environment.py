#!/usr/bin/env python3
"""Print a local environment report. Does not install packages."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.environment import inspect_environment  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect the local research machine.")
    parser.add_argument("--json", type=Path, help="Write the report to this JSON path.")
    args = parser.parse_args()
    report = inspect_environment()
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
