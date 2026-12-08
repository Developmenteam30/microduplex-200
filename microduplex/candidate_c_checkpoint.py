"""Candidate C checkpoint format. A trained claim without provenance is refused.

This module never calls an optimizer. The only state this milestone writes is
candidate_c_random_baseline, and only into a caller-supplied path.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from microduplex.candidate_c_config import ARCHITECTURE_VERSION, MODEL_ID, configuration_hash
from microduplex.dialogue_d1 import INIT_SEED
from microduplex.joint_loss import CODEBOOK_WEIGHTS, TERM_WEIGHTS
from microduplex.md011_experimental import CANDIDATE_C

FORMAT = "md013-candidate-c-1"
EXPECTED_PARAMETERS = 3_982_720
STATES = (
    "candidate_c_random_baseline",
    "candidate_c_training_ready",
    "candidate_c_training_in_progress",
    "candidate_c_trained",
    "candidate_c_best_validation",
)
# Writing any later state requires an external authorization record this milestone does not have.
AUTHORIZED_STATES = STATES[1:]


def _digest(model: torch.nn.Module) -> str:
    hasher = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        hasher.update(name.encode("utf-8"))
        hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def _require_baseline(model: torch.nn.Module) -> int:
    count = sum(parameter.numel() for parameter in model.parameters())
    if count != EXPECTED_PARAMETERS or model.shape != CANDIDATE_C:
        raise RuntimeError(f"checkpoint model is not candidate C ({count} parameters)")
    return count


def provenance_allows(state: str, provenance: dict) -> bool:
    if state not in STATES:
        return False
    if state == "candidate_c_random_baseline":
        return provenance.get("training_authorized") is False and int(provenance.get("optimizer_steps") or 0) == 0
    if provenance.get("training_authorized") is not True:
        return False
    steps = int(provenance.get("optimizer_steps") or 0)
    if state == "candidate_c_training_ready":
        return steps == 0 and provenance.get("data_gates_clear") is True
    if state in {"candidate_c_training_in_progress", "candidate_c_trained", "candidate_c_best_validation"}:
        return steps > 0 and bool(provenance.get("training_run_id"))
    return False


def save_random_baseline(path: Path, model: torch.nn.Module, *, assets: dict, environment: dict) -> dict:
    count = _require_baseline(model)
    provenance = {
        "training_authorized": False,
        "optimizer_steps": 0,
        "training_run_id": None,
        "data_gates_clear": False,
        "note": "Deterministic initializer snapshot. No optimizer has run.",
    }
    if not provenance_allows("candidate_c_random_baseline", provenance):
        raise RuntimeError("random baseline provenance was rejected")
    payload = {
        "format": FORMAT,
        "state": "candidate_c_random_baseline",
        "trained": False,
        "architecture_id": MODEL_ID,
        "architecture_version": ARCHITECTURE_VERSION,
        "configuration_sha256": configuration_hash(),
        "parameter_count": count,
        "optimizer": None,
        "scheduler": None,
        "rng": {"initialization_seed": INIT_SEED, "torch_cpu_rng": torch.get_rng_state()},
        "epoch": 0,
        "step": 0,
        "dataset_hashes": {},
        "split_hashes": {},
        "inventory_references": assets.get("inventory_references", {}),
        "encodec_sha256": assets["encodec_sha256"],
        "adapter_sha256": assets["adapter_sha256"],
        "teacher_id": None,
        "teacher_sha256": None,
        "loss_weights": {"terms": dict(TERM_WEIGHTS), "codebooks_unnormalized": list(CODEBOOK_WEIGHTS)},
        "validation_metrics": {},
        "environment": environment,
        "provenance": provenance,
        "state_sha256": _digest(model),
        "weights": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    if payload["trained"] or payload["state"] == "candidate_c_trained" or payload["optimizer"] is not None:
        raise RuntimeError("refusing a trained checkpoint")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    meta = {key: payload[key] for key in payload if key not in {"weights", "rng"}}
    meta["file_bytes"] = path.stat().st_size
    return meta


def load_random_baseline(path: Path, model: torch.nn.Module) -> dict:
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != FORMAT:
        raise RuntimeError("unexpected checkpoint format")
    if payload.get("state") != "candidate_c_random_baseline" or payload.get("trained") is not False:
        raise RuntimeError("refusing a checkpoint that is not the untrained baseline")
    if payload.get("optimizer") is not None or payload.get("scheduler") is not None:
        raise RuntimeError("refusing optimizer or scheduler state")
    if not provenance_allows("candidate_c_random_baseline", payload.get("provenance") or {}):
        raise RuntimeError("baseline provenance was rejected")
    if payload.get("parameter_count") != EXPECTED_PARAMETERS:
        raise RuntimeError("parameter count")
    if payload.get("configuration_sha256") != configuration_hash():
        raise RuntimeError("configuration hash")
    _require_baseline(model)
    model.load_state_dict(payload["weights"])
    digest = _digest(model)
    if digest != payload.get("state_sha256"):
        raise RuntimeError("checkpoint digest mismatch")
    return {
        "format": FORMAT,
        "state": payload["state"],
        "trained": False,
        "state_sha256": digest,
        "parameter_count": EXPECTED_PARAMETERS,
        "optimizer_steps": 0,
    }
