"""Joint loss plus optional duplex labels. Distillation stays off. Missing labels add nothing."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from microduplex.joint_loss import TERM_WEIGHTS, joint_loss

OPTIONAL_WEIGHTS = {"overlap": 0.0, "interruption": 0.0, "backchannel": 0.0}


def _optional_bce(logits: torch.Tensor | None, target: torch.Tensor | None, mask: torch.Tensor | None, weight: float):
    if weight <= 0 or logits is None or target is None or mask is None:
        return None, 0
    selected = mask.reshape(-1).to(dtype=torch.bool)
    count = int(selected.sum().item())
    if count == 0:
        return logits.new_zeros(()), 0
    labels = target.reshape(-1)[selected]
    if ((labels != 0) & (labels != 1)).any():
        raise ValueError("optional duplex targets must be 0 or 1 on labeled frames")
    score = logits.reshape(-1, logits.shape[-1])
    if score.shape[-1] != 2:
        raise ValueError("optional duplex logits are 2-way")
    value = score[selected, 1] - score[selected, 0]
    loss = F.binary_cross_entropy_with_logits(value, labels.to(dtype=value.dtype), reduction="mean")
    return loss, count


def synthetic_loss(
    code_logits: torch.Tensor,
    code_targets: torch.Tensor,
    code_mask: torch.Tensor,
    user_logits: torch.Tensor | None,
    user_targets: torch.Tensor | None,
    user_mask: torch.Tensor | None,
    companion_logits: torch.Tensor | None,
    companion_targets: torch.Tensor | None,
    companion_mask: torch.Tensor | None,
    turn_logits: torch.Tensor | None,
    turn_targets: torch.Tensor | None,
    turn_mask: torch.Tensor | None,
    optional: dict | None = None,
) -> dict:
    if TERM_WEIGHTS["distill"] != 0.0:
        raise RuntimeError("distillation must stay disabled")
    base = joint_loss(
        code_logits,
        code_targets,
        code_mask,
        user_logits,
        user_targets,
        user_mask,
        companion_logits,
        companion_targets,
        companion_mask,
        turn_logits,
        turn_targets,
        turn_mask,
        term_weights={"distill": 0.0},
    )
    total = base["loss"]
    optional = optional or {}
    for name, weight in OPTIONAL_WEIGHTS.items():
        piece, count = _optional_bce(
            optional.get(f"{name}_logits"),
            optional.get(f"{name}_targets"),
            optional.get(f"{name}_mask"),
            weight,
        )
        base["terms"][name] = {
            "status": "labeled" if count else "absent",
            "count": count,
            "weight": weight,
            "mean": float(piece.detach()) if piece is not None and count else 0.0,
        }
        if piece is not None and count and weight > 0:
            total = total + piece * weight
    base["loss"] = total
    base["distillation_enabled"] = False
    base["finite"] = bool(torch.isfinite(total.detach()).item())
    return base
