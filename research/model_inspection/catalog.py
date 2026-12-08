"""Read the local model catalog and report whether approved files are present.

This module does not contact the network and does not download checkpoints.
"""

from __future__ import annotations

from pathlib import Path

from microduplex.yaml_lite import parse_yaml


def load_catalog(path: Path) -> dict:
    return parse_yaml(path.read_text(encoding="utf-8"))


def inspect_catalog(path: Path, workspace: Path) -> dict:
    catalog = load_catalog(path)
    rows = []
    for teacher in catalog["teachers"]:
        local = teacher.get("local_path")
        present = False
        if isinstance(local, str) and local:
            present = (workspace / local).exists()
        rows.append(
            {
                "id": teacher["id"],
                "download_approved": teacher["download_approved"],
                "local_present": present,
                "listed_bytes": teacher.get("listed_bytes"),
                "action": "blocked_pending_approval" if not teacher["download_approved"] else "approved_but_not_fetched_by_this_script",
            }
        )
    return {"teachers": rows, "downloads_performed": False}
