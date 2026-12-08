"""Isolation check for the original C3 checkpoint."""

from __future__ import annotations

import hashlib
from pathlib import Path


ORIGINAL_C3_SHA256 = "cb18c98739d666cb61f0078800b5932740b65e87a67b084939f0bbd4d65fd497"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def isolation_issues(destination: Path, original: Path) -> list[str]:
    issues = []
    if destination.resolve() == original.resolve():
        issues.append("would_overwrite_original_c3")
    if not original.is_file() or file_sha256(original) != ORIGINAL_C3_SHA256:
        issues.append("original_c3_missing_or_changed")
    if "md003b3" in destination.parts:
        issues.append("destination_inside_original_run")
    return issues
