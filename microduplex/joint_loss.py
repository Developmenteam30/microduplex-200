"""Joint d1 losses. Labels are supplied by the caller. None is not filled in.

Hard acoustic targets are EnCodec ids. This module does not compare ids across codecs.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

CODEBOOKS = 8
VOCAB = 1024
# Coarse books carry more of the sum. The numbers are the readiness weights, not a tuned run.
CODEBOOK_WEIGHTS = (8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0)
TERM_WEIGHTS = {
    "codes": 1.0,
    "user_activity": 0.2,
    "companion_activity": 0.2,
    "turn": 0.2,
    "distill": 0.0,
}
STUDENT_CODEC = "encodec"
TEACHER_FRAME_MS = 80.0
STUDENT_FRAME_MS = 1000.0 / 75.0


def encodec_frames_per_teacher_frame() -> int:
    """One 80 ms teacher frame spans six 13.333 ms EnCodec frames. The ratio is time, not ids."""
    ratio = TEACHER_FRAME_MS / STUDENT_FRAME_MS
    if abs(ratio - 6.0) > 1e-6:
        raise RuntimeError(f"teacher/student frame ratio is {ratio}")
    return 6


def assert_same_codec_ids(teacher_codec: str, student_codec: str) -> None:
    if teacher_codec != student_codec:
        raise ValueError(
            f"{teacher_codec} ids and {student_codec} ids are different symbols and are not a loss"
        )


def assert_hard_targets_from_encodec(source: str) -> None:
    if source != STUDENT_CODEC:
        raise ValueError(f"hard token targets must be frozen EnCodec ids, got {source}")


def _normalize(weights: tuple[float, ...]) -> torch.Tensor:
    total = sum(weights)
    return torch.tensor([weight / total for weight in weights], dtype=torch.float32)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, int]:
    selected = mask.to(dtype=torch.bool)
    count = int(selected.sum().item())
    if count == 0:
        return values.new_zeros(()), 0
    return values[selected].mean(), count


def _activity_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, int]:
    if logits.shape[-1] != 2:
        raise ValueError("activity logits are 2-way")
    score = logits[..., 1] - logits[..., 0]
    flat_score = score.reshape(-1)
    flat_target = target.reshape(-1)
    flat_mask = mask.reshape(-1).to(dtype=torch.bool)
    count = int(flat_mask.sum().item())
    if count == 0:
        return logits.new_zeros(()), 0
    labels = flat_target[flat_mask].to(dtype=score.dtype)
    if ((labels != 0) & (labels != 1)).any():
        raise ValueError("activity targets must be 0 or 1 on labeled frames")
    loss = F.binary_cross_entropy_with_logits(flat_score[flat_mask], labels, reduction="mean")
    return loss, count


def _turn_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, int]:
    if logits.shape[-1] != 4:
        raise ValueError("turn logits are 4-way")
    flat_logits = logits.reshape(-1, 4)
    flat_target = target.reshape(-1)
    flat_mask = mask.reshape(-1).to(dtype=torch.bool)
    count = int(flat_mask.sum().item())
    if count == 0:
        return logits.new_zeros(()), 0
    labels = flat_target[flat_mask].to(dtype=torch.long)
    if ((labels < 0) | (labels > 3)).any():
        raise ValueError("turn targets must be in 0..3 on labeled frames")
    loss = F.cross_entropy(flat_logits[flat_mask], labels, reduction="mean")
    return loss, count


def _code_losses(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> tuple[list[torch.Tensor], list[int]]:
    if logits.shape[-2:] != (CODEBOOKS, VOCAB):
        raise ValueError(f"code logits must be [..., 8, 1024], got {tuple(logits.shape)}")
    losses = []
    counts = []
    for book in range(CODEBOOKS):
        flat_logits = logits[..., book, :].reshape(-1, VOCAB)
        flat_target = target[..., book].reshape(-1).to(dtype=torch.long)
        flat_mask = mask[..., book].reshape(-1).to(dtype=torch.bool)
        count = int(flat_mask.sum().item())
        counts.append(count)
        if count == 0:
            losses.append(logits.new_zeros(()))
            continue
        losses.append(F.cross_entropy(flat_logits[flat_mask], flat_target[flat_mask], reduction="mean"))
    return losses, counts


def joint_loss(
    code_logits: torch.Tensor | None,
    code_targets: torch.Tensor | None,
    code_mask: torch.Tensor | None,
    user_logits: torch.Tensor | None,
    user_targets: torch.Tensor | None,
    user_mask: torch.Tensor | None,
    companion_logits: torch.Tensor | None,
    companion_targets: torch.Tensor | None,
    companion_mask: torch.Tensor | None,
    turn_logits: torch.Tensor | None,
    turn_targets: torch.Tensor | None,
    turn_mask: torch.Tensor | None,
    student_hidden: torch.Tensor | None = None,
    teacher_hidden: torch.Tensor | None = None,
    distill_mask: torch.Tensor | None = None,
    term_weights: dict | None = None,
    hard_target_codec: str = STUDENT_CODEC,
) -> dict:
    """Weighted sum. A missing target with a positive weight is an error. A zero mask is unlabeled."""
    assert_hard_targets_from_encodec(hard_target_codec)
    weights = dict(TERM_WEIGHTS)
    if term_weights:
        weights.update(term_weights)
    book_weights = _normalize(CODEBOOK_WEIGHTS).to(
        dtype=torch.float32,
        device=code_logits.device if code_logits is not None else "cpu",
    )
    terms = {}
    total = None

    def add(name: str, value: torch.Tensor, count: int) -> None:
        nonlocal total
        weight = float(weights[name])
        status = "labeled" if count else "unlabeled"
        if weight > 0 and status == "labeled":
            weighted = value * weight
            total = weighted if total is None else total + weighted
        terms[name] = {
            "status": status,
            "count": count,
            "weight": weight,
            "mean": float(value.detach().float().cpu()) if count else 0.0,
        }

    if weights["codes"] > 0 and (code_logits is None or code_targets is None or code_mask is None):
        raise ValueError("code loss needs logits, targets, and a mask")
    if code_logits is not None:
        pieces, counts = _code_losses(code_logits, code_targets, code_mask)
        book_weights = book_weights.to(device=pieces[0].device)
        labeled = [piece for piece, count in zip(pieces, counts) if count]
        if labeled:
            stacked = torch.stack(pieces)
            present = torch.tensor([count > 0 for count in counts], device=stacked.device)
            # Unlabeled books stay at zero and do not take weight from the labeled books.
            combined = (stacked * book_weights.to(stacked.device) * present.to(stacked.dtype)).sum()
            add("codes", combined, sum(counts))
        else:
            add("codes", code_logits.new_zeros(()), 0)
        terms["codes"]["per_book_counts"] = counts
    else:
        terms["codes"] = {"status": "absent", "count": 0, "weight": float(weights["codes"]), "mean": 0.0}

    if weights["user_activity"] > 0 and (user_logits is None or user_targets is None or user_mask is None):
        raise ValueError("user activity loss needs logits, targets, and a mask")
    if user_logits is not None:
        value, count = _activity_bce(user_logits, user_targets, user_mask)
        add("user_activity", value, count)
    else:
        terms["user_activity"] = {"status": "absent", "count": 0, "weight": float(weights["user_activity"]), "mean": 0.0}

    if weights["companion_activity"] > 0 and (
        companion_logits is None or companion_targets is None or companion_mask is None
    ):
        raise ValueError("companion activity loss needs logits, targets, and a mask")
    if companion_logits is not None:
        value, count = _activity_bce(companion_logits, companion_targets, companion_mask)
        add("companion_activity", value, count)
    else:
        terms["companion_activity"] = {
            "status": "absent",
            "count": 0,
            "weight": float(weights["companion_activity"]),
            "mean": 0.0,
        }

    if weights["turn"] > 0 and (turn_logits is None or turn_targets is None or turn_mask is None):
        raise ValueError("turn loss needs logits, targets, and a mask")
    if turn_logits is not None:
        value, count = _turn_ce(turn_logits, turn_targets, turn_mask)
        add("turn", value, count)
    else:
        terms["turn"] = {"status": "absent", "count": 0, "weight": float(weights["turn"]), "mean": 0.0}

    distill_weight = float(weights["distill"])
    if distill_weight > 0 and (student_hidden is None or teacher_hidden is None or distill_mask is None):
        raise ValueError("distillation needs both hiddens and a mask")
    if student_hidden is not None and teacher_hidden is not None and distill_mask is not None and distill_weight > 0:
        if tuple(student_hidden.shape) != tuple(teacher_hidden.shape):
            raise ValueError("distillation hiddens must already share a shape; d1 has no extra projection")
        per_frame = (student_hidden - teacher_hidden).pow(2).mean(dim=-1)
        value, count = _masked_mean(per_frame, distill_mask)
        add("distill", value, count)
    else:
        terms["distill"] = {"status": "absent", "count": 0, "weight": distill_weight, "mean": 0.0}

    if total is None:
        anchor = next(
            tensor
            for tensor in (code_logits, user_logits, companion_logits, turn_logits, student_hidden)
            if tensor is not None
        )
        total = anchor.new_zeros(())
    supervised = sum(1 for item in terms.values() if item["status"] == "labeled" and item["weight"] > 0)
    return {
        "loss": total,
        "terms": terms,
        "supervised_terms": supervised,
        "codebook_weights": [float(value) for value in _normalize(CODEBOOK_WEIGHTS)],
    }
