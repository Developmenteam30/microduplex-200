"""Synthetic loss checks for Candidate C. No optimizer and no corpus labels."""

from __future__ import annotations

import torch

from microduplex.dialogue_d1 import INIT_SEED
from microduplex.joint_loss import (
    CODEBOOK_WEIGHTS,
    TERM_WEIGHTS,
    assert_hard_targets_from_encodec,
    assert_same_codec_ids,
    joint_loss,
)
from microduplex.md011_experimental import CANDIDATE_C, ExperimentalDialogue
from microduplex.train_forward import sequence_forward


def _model() -> ExperimentalDialogue:
    model = ExperimentalDialogue(CANDIDATE_C)
    model.reset_deterministic(INIT_SEED)
    return model


def _forward(model, user, companion, language, teacher):
    return sequence_forward(model, user, companion, language, teacher)


def run_checks() -> dict:
    torch.manual_seed(13)
    model = _model()
    model.eval()
    user = torch.randint(0, 1024, (1, 4, 8))
    companion = torch.randint(0, 1024, (1, 4, 8))
    language = torch.tensor([[0, 1, 2, 3]])
    with torch.no_grad():
        outputs = _forward(model, user, companion, language, companion)
    shapes = {key: list(value.shape) for key, value in outputs.items()}
    expected = {
        "hidden": [1, 4, 256],
        "code_logits": [1, 4, 8, 1024],
        "user_activity": [1, 4, 2],
        "companion_activity": [1, 4, 2],
        "turn_mode": [1, 4, 4],
    }
    with torch.no_grad():
        base = _forward(model, user[:1, :2], companion[:1, :2], language[:1, :2], companion[:1, :2])
        flipped = companion[:1, :2].clone()
        flipped[..., 0] = (flipped[..., 0] + 1) % 1024
        other = _forward(model, user[:1, :2], companion[:1, :2], language[:1, :2], flipped)
        book0_same = torch.equal(base["code_logits"][:, :, 0], other["code_logits"][:, :, 0])
        book1_moves = not torch.equal(base["code_logits"][:, :, 1], other["code_logits"][:, :, 1])

    model.train()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    short_user = torch.randint(0, 1024, (1, 2, 8))
    short_language = torch.tensor([[0, 1]])
    trained = _forward(model, short_user, short_user, short_language, short_user)
    labeled = joint_loss(
        trained["code_logits"],
        short_user,
        torch.ones(1, 2, 8, dtype=torch.bool),
        trained["user_activity"],
        torch.tensor([[0, 1]]),
        torch.ones(1, 2, dtype=torch.bool),
        trained["companion_activity"],
        torch.tensor([[1, 0]]),
        torch.ones(1, 2, dtype=torch.bool),
        trained["turn_mode"],
        torch.tensor([[0, 3]]),
        torch.ones(1, 2, dtype=torch.bool),
    )
    labeled["loss"].backward()
    changed = sum(int(not torch.equal(parameter, snapshot)) for parameter, snapshot in zip(model.parameters(), before))
    with_grad = sum(1 for parameter in model.parameters() if parameter.grad is not None)

    model.zero_grad(set_to_none=True)
    empty = joint_loss(
        trained["code_logits"].detach().requires_grad_(True),
        torch.full((1, 2, 8), 99),
        torch.zeros(1, 2, 8, dtype=torch.bool),
        trained["user_activity"].detach().requires_grad_(True),
        torch.full((1, 2), 7),
        torch.zeros(1, 2, dtype=torch.bool),
        trained["companion_activity"].detach().requires_grad_(True),
        torch.full((1, 2), 7),
        torch.zeros(1, 2, dtype=torch.bool),
        trained["turn_mode"].detach().requires_grad_(True),
        torch.full((1, 2), 9),
        torch.zeros(1, 2, dtype=torch.bool),
    )

    variable_targets = torch.randint(0, 1024, (2, 5, 8))
    variable_targets[1, 3:] = 0
    variable_mask = torch.zeros(2, 5, 8, dtype=torch.bool)
    variable_mask[0, :4] = True
    variable_mask[1, :2] = True
    garbage = variable_targets.clone()
    garbage[~variable_mask] = 5000
    variable_user = torch.randint(0, 1024, (2, 5, 8))
    variable_language = torch.zeros(2, 5, dtype=torch.long)
    with torch.no_grad():
        wide = _forward(model, variable_user, variable_user, variable_language, variable_targets)
    frame_mask = variable_mask[..., 0]
    variable = joint_loss(
        wide["code_logits"],
        garbage,
        variable_mask,
        wide["user_activity"],
        torch.zeros(2, 5, dtype=torch.long),
        frame_mask,
        wide["companion_activity"],
        torch.ones(2, 5, dtype=torch.long),
        frame_mask,
        wide["turn_mode"],
        torch.zeros(2, 5, dtype=torch.long),
        frame_mask,
    )

    bad_activity = False
    try:
        joint_loss(
            None,
            None,
            None,
            trained["user_activity"].detach(),
            torch.tensor([[2, 0]]),
            torch.ones(1, 2, dtype=torch.bool),
            None,
            None,
            None,
            None,
            None,
            None,
            term_weights={"codes": 0.0, "user_activity": 0.2, "companion_activity": 0.0, "turn": 0.0, "distill": 0.0},
        )
    except ValueError:
        bad_activity = True

    mimi_rejected = False
    try:
        assert_same_codec_ids("mimi", "encodec")
    except ValueError:
        mimi_rejected = True
    encodec_ok = True
    try:
        assert_hard_targets_from_encodec("encodec")
    except ValueError:
        encodec_ok = False

    distill_shape_rejected = False
    try:
        joint_loss(
            trained["code_logits"].detach(),
            short_user,
            torch.ones(1, 2, 8, dtype=torch.bool),
            trained["user_activity"].detach(),
            torch.zeros(1, 2, dtype=torch.long),
            torch.ones(1, 2, dtype=torch.bool),
            trained["companion_activity"].detach(),
            torch.zeros(1, 2, dtype=torch.long),
            torch.ones(1, 2, dtype=torch.bool),
            trained["turn_mode"].detach(),
            torch.zeros(1, 2, dtype=torch.long),
            torch.ones(1, 2, dtype=torch.bool),
            student_hidden=trained["hidden"].detach(),
            teacher_hidden=torch.zeros(1, 2, 512),
            distill_mask=torch.ones(1, 2, dtype=torch.bool),
            term_weights={"distill": 1.0},
        )
    except ValueError:
        distill_shape_rejected = True

    return {
        "source": "synthetic",
        "shapes_match": shapes == expected,
        "shapes": shapes,
        "teacher_force_book0_unchanged": book0_same,
        "teacher_force_book1_changes": book1_moves,
        "labeled_loss_finite": bool(torch.isfinite(labeled["loss"].detach()).item()),
        "per_book_counts": labeled["terms"]["codes"]["per_book_counts"],
        "backward_parameters_changed": changed,
        "parameters_with_grad": with_grad,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "optimizer_step": False,
        "empty_mask_supervised_terms": empty["supervised_terms"],
        "empty_mask_loss": float(empty["loss"].detach()),
        "empty_mask_does_not_require_grad": not empty["loss"].requires_grad,
        "variable_length_finite": bool(torch.isfinite(variable["loss"].detach()).item()),
        "variable_length_code_count": variable["terms"]["codes"]["count"],
        "invalid_activity_rejected": bad_activity,
        "mimi_ids_rejected": mimi_rejected,
        "encodec_hard_targets_accepted": encodec_ok,
        "distill_default_weight": TERM_WEIGHTS["distill"],
        "distill_width_mismatch_rejected": distill_shape_rejected,
        "term_weights": dict(TERM_WEIGHTS),
        "codebook_weights_unnormalized": list(CODEBOOK_WEIGHTS),
        "weights_are_readiness_defaults": True,
        "loss_coefficients_tuned": False,
    }
