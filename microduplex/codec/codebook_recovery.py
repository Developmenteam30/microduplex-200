"""Dead-code recovery for the gradient-updated residual vector quantizer.

The codec quantizer is not an EMA quantizer. Each codebook is an
``nn.Embedding`` trained by the codebook and commitment losses. Entries that
receive no assignments get no gradient, so recovery copies the residual that
entered that stage and clears the matching Adam moments. There are no EMA
counts or sums to update.
"""

from __future__ import annotations

import math

import torch


OBSERVATION_STEPS = 50
INACTIVE_BELOW = 1
RESERVOIR_LIMIT = 256


class DeadCodeRecovery:
    def __init__(self, codebooks: int, codebook_size: int, latent: int, window: int = OBSERVATION_STEPS):
        self.window = window
        self.inactive_below = INACTIVE_BELOW
        self.steps = 0
        self.counts = [torch.zeros(codebook_size, dtype=torch.float64) for _ in range(codebooks)]
        self.reservoir = [[] for _ in range(codebooks)]
        self.latent = latent
        self.revivals = []

    def observe(self, quantizer) -> None:
        indices = quantizer.last_indices.detach().cpu()
        for book, residual in enumerate(quantizer.last_stage_residuals):
            chosen = indices[0, book].reshape(-1).to(dtype=torch.int64)
            ones = torch.ones(chosen.shape[0], dtype=torch.float64)
            self.counts[book].scatter_add_(0, chosen, ones)
            vectors = residual.detach().transpose(1, 2).reshape(-1, self.latent).cpu()
            for vector in vectors:
                if len(self.reservoir[book]) < RESERVOIR_LIMIT:
                    self.reservoir[book].append(vector.clone())
        self.steps += 1

    def ready(self) -> bool:
        return self.steps >= self.window

    def revive(self, quantizer, optimizer) -> dict:
        books = []
        for book, embedding in enumerate(quantizer.codebooks):
            counts = self.counts[book]
            dead = (counts < self.inactive_below).nonzero(as_tuple=False).flatten()
            active = int((counts >= self.inactive_below).sum())
            replaced = []
            pool = self.reservoir[book]
            for slot, code_id in enumerate(dead.tolist()):
                if slot >= len(pool):
                    break
                vector = pool[slot].to(device=embedding.weight.device, dtype=embedding.weight.dtype)
                if not torch.isfinite(vector).all():
                    continue
                with torch.no_grad():
                    embedding.weight[code_id].copy_(vector)
                    _reset_adam_row(optimizer, embedding.weight, code_id)
                replaced.append(int(code_id))
            books.append({
                "codebook": book,
                "active_entries": active,
                "dead_entries": int(dead.numel()),
                "dead_code_fraction": float(dead.numel()) / float(counts.numel()),
                "replaced_entries": len(replaced),
                "perplexity": _perplexity(counts),
                "assignment_histogram": _histogram(counts),
                "healthy_entries_replaced": 0,
            })
            self.counts[book].zero_()
            self.reservoir[book].clear()
        self.steps = 0
        record = {
            "observation_steps": self.window,
            "inactive_below": self.inactive_below,
            "quantizer": "residual_vector_quantization",
            "embedding_update": "gradient",
            "ema": None,
            "codebooks": books,
        }
        self.revivals.append(record)
        return record


def _reset_adam_row(optimizer, parameter: torch.Tensor, row: int) -> None:
    state = optimizer.state.get(parameter)
    if not state:
        return
    for key in ("exp_avg", "exp_avg_sq"):
        moment = state.get(key)
        if moment is not None:
            moment[row].zero_()


def _perplexity(counts: torch.Tensor) -> float:
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    probabilities = counts[counts > 0] / total
    entropy = float(-(probabilities * probabilities.log()).sum())
    return math.exp(entropy)


def _histogram(counts: torch.Tensor) -> dict:
    positive = counts[counts > 0]
    if positive.numel() == 0:
        return {"0": int(counts.numel())}
    buckets = {}
    for value in positive.tolist():
        key = str(int(value))
        buckets[key] = buckets.get(key, 0) + 1
    buckets["0"] = int((counts == 0).sum())
    return buckets
