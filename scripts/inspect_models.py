#!/usr/bin/env python3
"""Report catalogued teacher checkpoints without downloading them."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.model_inspection.catalog import inspect_catalog  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect the local model catalog.")
    parser.add_argument("--catalog", type=Path, default=ROOT / "configs" / "models.yaml")
    args = parser.parse_args()
    report = inspect_catalog(args.catalog, ROOT)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
