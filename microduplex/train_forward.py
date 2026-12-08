"""Sequence forward for d1 training graphs.

The modules and widths are the DialogueD1 modules. The temporal mask is the
training form of the KV cache: position t attends to keys in
[t - max_context + 1, t]. Depth is teacher-forced with the true previous code.
Nothing here writes weights.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from microduplex.dialogue_d1 import CODEBOOKS, VOCAB, DialogueD1, apply_rope


def _causal_attention(attn, x: torch.Tensor, positions: torch.Tensor, max_context: int) -> torch.Tensor:
    batch, time, _width = x.shape
    q = attn.q(x).view(batch, time, attn.heads, attn.head_dim).transpose(1, 2)
    k = attn.k(x).view(batch, time, attn.kv_heads, attn.head_dim).transpose(1, 2)
    v = attn.v(x).view(batch, time, attn.kv_heads, attn.head_dim).transpose(1, 2)
    q = apply_rope(q, positions)
    k = apply_rope(k, positions)
    repeat = attn.heads // attn.kv_heads
    k_rep = k.repeat_interleave(repeat, dim=1)
    v_rep = v.repeat_interleave(repeat, dim=1)
    scale = 1.0 / math.sqrt(attn.head_dim)
    scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scale
    index = torch.arange(time, device=x.device)
    visible = (index[None, :] <= index[:, None]) & (index[None, :] > index[:, None] - max_context)
    scores = scores.masked_fill(~visible.view(1, 1, time, time), torch.finfo(scores.dtype).min)
    mixed = torch.matmul(torch.softmax(scores, dim=-1), v_rep)
    flat = mixed.transpose(1, 2).contiguous().view(batch, time, attn.heads * attn.head_dim)
    return attn.o(flat)


def _temporal_sequence(model: DialogueD1, user_ids: torch.Tensor, companion_ids: torch.Tensor, language_ids: torch.Tensor) -> torch.Tensor:
    offsets = model.code_offset.weight
    user = model.acoustic(user_ids) + offsets
    companion = model.acoustic(companion_ids) + offsets
    hidden = user.sum(dim=2) + model.role.weight[0]
    hidden = hidden + companion.sum(dim=2) + model.role.weight[1]
    hidden = hidden + model.language(language_ids)
    positions = torch.arange(hidden.shape[1], device=hidden.device)
    x = hidden
    for block in model.temporal:
        x = x + _causal_attention(block.attn, block.norm1(x), positions, block.attn.max_context)
        x = x + block.mlp(block.norm2(x))
    return model.temporal_norm(x)


def _depth_logits(model: DialogueD1, hidden: torch.Tensor, teacher_codes: torch.Tensor) -> torch.Tensor:
    batch, time, _width = hidden.shape
    flat = hidden.reshape(batch * time, hidden.shape[-1])
    projected = model.depth_proj(flat)
    codes = teacher_codes.reshape(batch * time, CODEBOOKS)
    cache = [{"k": None, "v": None} for _ in model.depth]
    pieces = []
    for step in range(CODEBOOKS):
        token = projected + model.depth_step.weight[step]
        if step > 0:
            token = token + model.depth_code(codes[:, step - 1])
        token = token.unsqueeze(1)
        positions = torch.tensor([step], device=hidden.device, dtype=torch.long)
        for index, block in enumerate(model.depth):
            token, cache[index] = block(token, positions, cache[index])
        normed = model.depth_norm(token[:, 0, :])
        pieces.append(F.linear(normed, model.depth_code.weight, model.code_bias[step]))
    return torch.stack(pieces, dim=1).view(batch, time, CODEBOOKS, VOCAB)


def sequence_forward(
    model: DialogueD1,
    user_ids: torch.Tensor,
    companion_ids: torch.Tensor,
    language_ids: torch.Tensor,
    teacher_codes: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """user_ids and companion_ids are [batch, time, 8]. Companion ids are already the t-1 frame."""
    if user_ids.shape != companion_ids.shape or user_ids.shape[-1] != CODEBOOKS:
        raise ValueError("user and companion ids are [batch, time, 8]")
    if teacher_codes.shape != user_ids.shape:
        raise ValueError("teacher codes match the user id shape and are EnCodec ids")
    if language_ids.shape != user_ids.shape[:2]:
        raise ValueError("language ids are [batch, time]")
    hidden = _temporal_sequence(model, user_ids, companion_ids, language_ids)
    return {
        "hidden": hidden,
        "code_logits": _depth_logits(model, hidden, teacher_codes),
        "user_activity": model.user_activity(hidden),
        "companion_activity": model.companion_activity(hidden),
        "turn_mode": model.turn_mode(hidden),
    }
