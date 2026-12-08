"""Keep the FSQ run away from the C3 and C3-D checkpoints."""

from __future__ import annotations

from pathlib import Path


C3_SHA256 = "cb18c98739d666cb61f0078800b5932740b65e87a67b084939f0bbd4d65fd497"
C3D_SHA256 = "47fd9a5cc4a650a1f3ed66c694c59fcdb76922a0343e47f96b6f78762a70750a"
FSQ_D1_SHA256 = "7767a299b9ec5173362b25c14f5af013bab9485bda8123fdbdb818884921254d"
PROTECTED_PARTS = ("md003b3", "md003c1", "md003c2")
D3_BLOCKED_PARTS = PROTECTED_PARTS + ("md003d1", "md003d2")


def destination_issues(destination: Path) -> list[str]:
    issues = []
    if any(part in PROTECTED_PARTS for part in destination.parts):
        issues.append("destination_overwrites_previous_experiment")
    if destination.name in {"best.pt", "last.pt"} and "md003d1" not in destination.parts:
        issues.append("destination_outside_fsq_experiment")
    return issues


def d3_destination_issues(destination: Path) -> list[str]:
    """FSQ-D3 writes only under its own checkpoint directory."""
    issues = []
    if any(part in D3_BLOCKED_PARTS for part in destination.parts):
        issues.append("destination_overwrites_previous_experiment")
    if "md003d3" not in destination.parts:
        issues.append("destination_outside_fsq_d3")
    return issues
