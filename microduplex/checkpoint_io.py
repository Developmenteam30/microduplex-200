"""Readiness checkpoint format. A trained flag is refused. Optimizer state is not stored."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, INIT_SEED

FORMAT = "md010-readiness-1"


def _digest(model: torch.nn.Module) -> str:
    hasher = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        hasher.update(name.encode("utf-8"))
        hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def save_readiness(path: Path, model: torch.nn.Module) -> dict:
    count = sum(parameter.numel() for parameter in model.parameters())
    if count != EXPECTED_PARAMETERS:
        raise RuntimeError(f"parameter count {count}")
    payload = {
        "format": FORMAT,
        "trained": False,
        "optimizer": None,
        "init_seed": INIT_SEED,
        "parameter_count": count,
        "state_sha256": _digest(model),
        "state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    if payload["trained"] or payload["optimizer"] is not None:
        raise RuntimeError("MD-010 does not store a trained checkpoint or an optimizer")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return {key: payload[key] for key in payload if key != "state"}


def load_readiness(path: Path, model: torch.nn.Module) -> dict:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != FORMAT:
        raise RuntimeError("unexpected checkpoint format")
    if payload.get("trained") is not False or payload.get("optimizer") is not None:
        raise RuntimeError("refusing a trained checkpoint or an optimizer state")
    if payload.get("parameter_count") != EXPECTED_PARAMETERS:
        raise RuntimeError("parameter count")
    model.load_state_dict(payload["state"])
    digest = _digest(model)
    if digest != payload.get("state_sha256"):
        raise RuntimeError("checkpoint digest mismatch")
    return {"format": FORMAT, "trained": False, "state_sha256": digest, "parameter_count": EXPECTED_PARAMETERS}
