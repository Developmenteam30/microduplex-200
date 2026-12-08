"""Optimizer plumbing for a disposable fixture. Candidate C and d1 cannot be stepped."""

from __future__ import annotations

import torch
from torch import nn

HYPERPARAMETERS = {
    "seed": 20261207,
    "learning_rate": 1e-4,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "grad_accumulation_steps": 1,
    "mixed_precision": False,
    "mixed_precision_reason": "FP16 was not verified safe for this stack in MD-011.",
    "scheduler": "constant",
    "early_stopping_patience": None,
    "device_preference": "cpu",
    "mps_assumed_faster": False,
}


def _guard(model: nn.Module) -> None:
    name = type(model).__name__
    if name in {"DialogueD1", "ExperimentalDialogue"}:
        raise RuntimeError(f"optimizer step on {name} is not authorized")


def build_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    _guard(model)
    return torch.optim.AdamW(model.parameters(), lr=HYPERPARAMETERS["learning_rate"], weight_decay=HYPERPARAMETERS["weight_decay"])


def apply_step(model: nn.Module, optimizer: torch.optim.Optimizer) -> dict:
    _guard(model)
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), HYPERPARAMETERS["grad_clip"])
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {"stepped": True, "architecture": "md016-disposable", "grad_norm": float(grad_norm), "mixed_precision": False}


class DisposableProbe(nn.Module):
    """A four-parameter stand-in. Its weights are not a Candidate C checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.map = nn.Linear(2, 1, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.map(inputs)
