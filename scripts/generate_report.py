#!/usr/bin/env python3
"""Write a benchmark report in JSON and Markdown.

Measured values are accepted only when the input marks them as measured.
The default report records the 200 MB target and leaves every metric unmeasured.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.environment import inspect_environment  # noqa: E402
from microduplex.reports import build_report, write_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a MicroDuplex benchmark report.")
    parser.add_argument("--experiment-id", default="MD-001")
    parser.add_argument("--metrics", type=Path, help="JSON object of measurements. Omit for an empty report.")
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    args = parser.parse_args()
    metrics = json.loads(args.metrics.read_text(encoding="utf-8")) if args.metrics else {}
    report = build_report(
        experiment_id=args.experiment_id,
        system=inspect_environment(),
        metrics=metrics,
        notes=["No teacher benchmark has been run in this phase."],
    )
    write_report(report, args.json_out, args.markdown_out)
    print(json.dumps({"json": str(args.json_out), "markdown": str(args.markdown_out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
