"""Convert official FLEURS validation and test audio.

Training files are not moved and the training manifest is not rewritten.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util

from microduplex.external_audio import provenance_allows_download  # noqa: E402

_spec = importlib.util.spec_from_file_location("prepare_fleurs_train", ROOT / "scripts" / "prepare_fleurs_train.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
PROVENANCE = _module.PROVENANCE
process_file = _module.process_file


EVAL_SPLITS = ("validation", "test")


def main() -> int:
    issues = provenance_allows_download(PROVENANCE)
    if issues:
        print(json.dumps({"download_blocked": issues}))
        return 2
    jobs = [
        ("hi_in", "hindi"),
        ("en_us", "english"),
    ]
    summaries = []
    manifest = []
    for config, language in jobs:
        for split in EVAL_SPLITS:
            path = ROOT / "datasets" / "external" / "fleurs" / config / f"{split}-00000-of-00001.parquet"
            if not path.exists():
                print(f"missing {path}")
                return 2
            summary = process_file(path, language, config, split)
            manifest.extend(summary.pop("manifest_rows"))
            summary["split"] = split
            summary["language"] = language
            summaries.append(summary)
    manifest_path = ROOT / "datasets" / "external" / "fleurs" / "eval_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in manifest:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "milestone": "MD-003B2",
        "training_started": False,
        "configs": summaries,
        "manifest": str(manifest_path.relative_to(ROOT)),
        "manifest_rows": len(manifest),
    }
    out = ROOT / "reports" / "md003b2_eval_counts.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
