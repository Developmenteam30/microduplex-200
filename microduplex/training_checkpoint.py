"""Synthetic checkpoint files. They cannot be labeled trained and cannot replace Candidate C."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn

FORBIDDEN_NAMES = {"candidate_c", "c_compact", "dialogue_d1", "d1", "encodec"}


def _digest(model: nn.Module) -> str:
    hasher = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        hasher.update(name.encode("utf-8"))
        hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def assert_disposable_path(path: Path) -> None:
    parts = {part.lower() for part in Path(path).parts}
    if parts & {"checkpoints", "production", "models"}:
        raise RuntimeError("synthetic checkpoints stay outside production checkpoint directories")
    if FORBIDDEN_NAMES & {Path(path).stem.lower()}:
        raise RuntimeError("refusing a production checkpoint name")


def save_disposable(path: Path, model: nn.Module, *, seed: int) -> dict:
    assert_disposable_path(path)
    if type(model).__name__ != "DisposableProbe":
        raise RuntimeError("only the disposable probe can be saved here")
    payload = {
        "format": "md016-synthetic-1",
        "trained": False,
        "synthetic": True,
        "architecture_id": "md016-disposable",
        "real_training_executed": False,
        "dataset_provenance": "md016-synthetic-fixture",
        "consent_reference": "md016-synthetic-only",
        "seed": seed,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "state_sha256": _digest(model),
        "weights": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    if payload["trained"]:
        raise RuntimeError("refusing a trained label")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    payload["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {key: value for key, value in payload.items() if key != "weights"}


def load_disposable(path: Path, model: nn.Module) -> dict:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("trained") is not False or payload.get("synthetic") is not True:
        raise RuntimeError("refusing a non-synthetic checkpoint")
    if payload.get("architecture_id") != "md016-disposable" or type(model).__name__ != "DisposableProbe":
        raise RuntimeError("architecture mismatch")
    model.load_state_dict(payload["weights"])
    if _digest(model) != payload.get("state_sha256"):
        raise RuntimeError("digest mismatch")
    return {"trained": False, "architecture_id": payload["architecture_id"], "state_sha256": payload["state_sha256"]}


def quarantine(path: Path, quarantine_dir: Path) -> dict:
    """Move a synthetic file aside. This is not machine unlearning and not a withdrawal remedy."""
    path = Path(path)
    quarantine_dir = Path(quarantine_dir)
    assert_disposable_path(quarantine_dir / path.name)
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    destination = quarantine_dir / path.name
    path.replace(destination)
    return {
        "quarantined": str(destination),
        "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "unlearning_claimed": False,
        "withdrawal_policy": "MD-015 checkpoint choice is still open",
    }
