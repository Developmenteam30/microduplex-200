"""Theoretical MD-002 package budget.

The YAML file is a design cap. It is not a measured checkpoint.
"""

from __future__ import annotations

from pathlib import Path

from microduplex.package_size import PACKAGE_LIMIT_BYTES
from microduplex.yaml_lite import parse_yaml


def load_budget(path: Path) -> dict:
    budget = parse_yaml(path.read_text(encoding="utf-8"))
    allocations = budget["allocations"]
    total_bytes = sum(item["bytes"] for item in allocations)
    total_params = sum(item["params"] for item in allocations)
    budget["total_bytes"] = total_bytes
    budget["total_params"] = total_params
    budget["under_limit"] = total_bytes < PACKAGE_LIMIT_BYTES
    budget["limit_bytes"] = PACKAGE_LIMIT_BYTES
    return budget


def require_under_limit(budget: dict) -> None:
    if budget["estimate_kind"] != "theoretical":
        raise ValueError("This budget checker only accepts theoretical design caps")
    if budget["precision"] != "int8":
        raise ValueError("The accepted shipment precision for this cap is int8")
    if not budget["under_limit"]:
        raise ValueError(f"Budget {budget['total_bytes']} is not strictly below {budget['limit_bytes']}")
    for item in budget["allocations"]:
        if item["bytes"] < 0 or item["params"] < 0:
            raise ValueError(f"Negative allocation: {item['id']}")
        if item["id"] != "reserve" and item["bytes"] != item["params"]:
            raise ValueError(f"{item['id']} must use one byte per parameter at int8")
        if item["id"] == "reserve" and item["params"] != 0:
            raise ValueError("Reserve is storage, not parameters")
