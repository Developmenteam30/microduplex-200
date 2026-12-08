"""Implementation variants for the d1 step.

The baseline class in dialogue_d1.py is unchanged. These functions call the same
parameters and are accepted only when a frame matches that class within the
tolerances below. Codes must match exactly. Nothing here is trained or saved.
"""

from __future__ import annotations

import math
import time

import torch
from torch import nn

from microduplex.dialogue_d1 import CODEBOOKS, StepResult, apply_rope

# Hidden states and label heads must land inside this band. Codes must be identical.
EQUIV_ATOL = 1e-5
EQUIV_RTOL = 1e-5

MODES = ("repeat", "grouped", "prealloc", "combined", "sdp", "cached_rope", "stack")


def within_tolerance(actual: torch.Tensor, reference: torch.Tensor) -> bool:
    return bool(torch.allclose(actual, reference, atol=EQUIV_ATOL, rtol=EQUIV_RTOL))


def max_abs(actual: torch.Tensor, reference: torch.Tensor) -> float:
    return float((actual - reference).abs().max().item())


def memory_motion_bytes(context: int) -> dict:
    """Bytes moved by the baseline temporal cache and the GQA repeat, per frame.

    Depth context is at most 8, so its copies are reported separately and are
    not part of the temporal figure. This is an allocation size, not a MAC count.
    """
    temporal_layers, kv_heads, query_heads, head_dim = 8, 4, 8, 64
    element = 4
    temporal_cache = temporal_layers * 2 * kv_heads * context * head_dim * element
    temporal_repeat = temporal_layers * 2 * query_heads * context * head_dim * element
    depth_repeat = 0
    depth_cache = 0
    for length in range(1, CODEBOOKS + 1):
        depth_repeat += 2 * 2 * 4 * length * head_dim * element
        depth_cache += 2 * 2 * 2 * length * head_dim * element
    return {
        "context_frames": context,
        "dtype_bytes": element,
        "temporal_cache_and_cat_bytes": temporal_cache,
        "temporal_gqa_repeat_bytes": temporal_repeat,
        "depth_cache_and_cat_bytes_summed_over_steps": depth_cache,
        "depth_gqa_repeat_bytes_summed_over_steps": depth_repeat,
    }


class SlotCache:
    """Fixed K/V buffers. The steady state shifts one frame without torch.cat."""

    def __init__(self, batch: int, kv_heads: int, head_dim: int, max_context: int):
        self.max_context = max_context
        self.n = 0
        shape = (batch, kv_heads, max_context, head_dim)
        self.k = torch.empty(shape)
        self.v = torch.empty(shape)
        self.k_spare = torch.empty(shape)
        self.v_spare = torch.empty(shape)

    def frames(self) -> int:
        return self.n

    def append(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.n < self.max_context:
            self.k[:, :, self.n : self.n + 1].copy_(k)
            self.v[:, :, self.n : self.n + 1].copy_(v)
            self.n += 1
            return self.k[:, :, : self.n], self.v[:, :, : self.n]
        self.k_spare[:, :, :-1].copy_(self.k[:, :, 1:])
        self.v_spare[:, :, :-1].copy_(self.v[:, :, 1:])
        self.k_spare[:, :, -1:].copy_(k)
        self.v_spare[:, :, -1:].copy_(v)
        self.k, self.k_spare = self.k_spare, self.k
        self.v, self.v_spare = self.v_spare, self.v
        return self.k, self.v


def empty_dict_cache(model: nn.Module) -> list[dict]:
    return [{"k": None, "v": None} for _ in model.temporal]


def empty_slots(model: nn.Module, max_context: int) -> list[SlotCache]:
    slots = []
    for block in model.temporal:
        attn = block.attn
        slots.append(SlotCache(1, attn.kv_heads, attn.head_dim, max_context))
    return slots


def clone_dict_cache(cache: list[dict]) -> list[dict]:
    cloned = []
    for layer in cache:
        cloned.append(
            {
                "k": None if layer["k"] is None else layer["k"].clone(),
                "v": None if layer["v"] is None else layer["v"].clone(),
            }
        )
    return cloned


def slots_from_dict(cache: list[dict], max_context: int) -> list[SlotCache]:
    slots = []
    for layer in cache:
        key = layer["k"]
        value = layer["v"]
        if key is None or value is None:
            raise RuntimeError("a slot cache needs a filled baseline cache")
        slot = SlotCache(key.shape[0], key.shape[1], key.shape[3], max_context)
        length = key.shape[2]
        if length > max_context:
            raise RuntimeError(f"cache length {length} exceeds {max_context}")
        slot.k[:, :, :length].copy_(key)
        slot.v[:, :, :length].copy_(value)
        slot.n = length
        slots.append(slot)
    return slots


def _uses_slots(mode: str) -> bool:
    return mode in ("prealloc", "combined", "stack")


def initial_cache(model: nn.Module, mode: str, max_context: int):
    if mode not in MODES:
        raise ValueError(mode)
    if _uses_slots(mode):
        return empty_slots(model, max_context)
    return empty_dict_cache(model)


def cache_from_baseline(cache: list[dict], mode: str, max_context: int):
    if mode not in MODES:
        raise ValueError(mode)
    if _uses_slots(mode):
        return slots_from_dict(cache, max_context)
    return clone_dict_cache(cache)


def cache_frames(cache, mode: str) -> int:
    if _uses_slots(mode):
        return cache[0].frames()
    key = cache[0]["k"]
    return 0 if key is None else int(key.shape[2])


_TEMPORAL_POSITION = torch.zeros(1, dtype=torch.long)
_DEPTH_POSITIONS = [torch.tensor([step], dtype=torch.long) for step in range(CODEBOOKS)]


def _add(bucket: dict | None, name: str, started: float) -> None:
    if bucket is None:
        return
    bucket[name] = bucket.get(name, 0.0) + (time.perf_counter() - started)


def _mark(bucket: dict | None) -> float:
    if bucket is None:
        return 0.0
    return time.perf_counter()


def _project(attn, x: torch.Tensor, positions: torch.Tensor, bucket: dict | None, prefix: str, cis=None):
    batch = x.shape[0]
    started = _mark(bucket)
    q = attn.q(x).view(batch, -1, attn.heads, attn.head_dim).transpose(1, 2)
    k = attn.k(x).view(batch, -1, attn.kv_heads, attn.head_dim).transpose(1, 2)
    v = attn.v(x).view(batch, -1, attn.kv_heads, attn.head_dim).transpose(1, 2)
    _add(bucket, f"{prefix}_attn_qkv", started)
    started = _mark(bucket)
    if cis is None:
        q = apply_rope(q, positions)
        k = apply_rope(k, positions)
    else:
        cos, sin = cis
        q = apply_cached_rope(q, cos, sin)
        k = apply_cached_rope(k, cos, sin)
    _add(bucket, f"{prefix}_rope", started)
    return q, k, v


def mix_repeated(q: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor, attn, bucket: dict | None, prefix: str):
    repeat = attn.heads // attn.kv_heads
    started = _mark(bucket)
    k_rep = k_all.repeat_interleave(repeat, dim=1)
    v_rep = v_all.repeat_interleave(repeat, dim=1)
    _add(bucket, f"{prefix}_gqa_repeat", started)
    scale = 1.0 / math.sqrt(attn.head_dim)
    started = _mark(bucket)
    scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scale
    _add(bucket, f"{prefix}_attn_scores", started)
    started = _mark(bucket)
    probs = torch.softmax(scores, dim=-1)
    _add(bucket, f"{prefix}_attn_softmax", started)
    started = _mark(bucket)
    mixed = torch.matmul(probs, v_rep)
    _add(bucket, f"{prefix}_attn_values", started)
    return mixed


def mix_grouped(q: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor, attn, bucket: dict | None, prefix: str):
    """Same pairings as repeat_interleave, without materializing a repeated K/V."""
    batch, _, query_time, _ = q.shape
    repeat = attn.heads // attn.kv_heads
    if bucket is not None:
        bucket[f"{prefix}_gqa_repeat"] = bucket.get(f"{prefix}_gqa_repeat", 0.0)
    q_grouped = q.reshape(batch, attn.kv_heads, repeat, query_time, attn.head_dim)
    scale = 1.0 / math.sqrt(attn.head_dim)
    started = _mark(bucket)
    scores = torch.matmul(q_grouped, k_all.transpose(-1, -2).unsqueeze(2)) * scale
    _add(bucket, f"{prefix}_attn_scores", started)
    started = _mark(bucket)
    probs = torch.softmax(scores, dim=-1)
    _add(bucket, f"{prefix}_attn_softmax", started)
    started = _mark(bucket)
    mixed = torch.matmul(probs, v_all.unsqueeze(2))
    _add(bucket, f"{prefix}_attn_values", started)
    return mixed.reshape(batch, attn.heads, query_time, attn.head_dim)


def mix_sdp(q: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor, attn, bucket: dict | None, prefix: str):
    """Scaled-dot-product kernel. Torch 2.2 still needs the repeated K/V."""
    repeat = attn.heads // attn.kv_heads
    started = _mark(bucket)
    k_rep = k_all.repeat_interleave(repeat, dim=1)
    v_rep = v_all.repeat_interleave(repeat, dim=1)
    _add(bucket, f"{prefix}_gqa_repeat", started)
    started = _mark(bucket)
    mixed = torch.nn.functional.scaled_dot_product_attention(q, k_rep, v_rep)
    _add(bucket, f"{prefix}_attn_scores", started)
    if bucket is not None:
        bucket[f"{prefix}_attn_softmax"] = bucket.get(f"{prefix}_attn_softmax", 0.0)
        bucket[f"{prefix}_attn_values"] = bucket.get(f"{prefix}_attn_values", 0.0)
    return mixed


def _output(attn, mixed: torch.Tensor, bucket: dict | None, prefix: str) -> torch.Tensor:
    batch = mixed.shape[0]
    started = _mark(bucket)
    flat = mixed.transpose(1, 2).contiguous().view(batch, -1, attn.heads * attn.head_dim)
    out = attn.o(flat)
    _add(bucket, f"{prefix}_attn_out", started)
    return out


def _append_dict(cache: dict, k: torch.Tensor, v: torch.Tensor, max_context: int, bucket: dict | None, prefix: str):
    started = _mark(bucket)
    if cache["k"] is None:
        k_all, v_all = k, v
    else:
        k_all = torch.cat((cache["k"], k), dim=2)
        v_all = torch.cat((cache["v"], v), dim=2)
    if k_all.shape[2] > max_context:
        k_all = k_all[:, :, -max_context:]
        v_all = v_all[:, :, -max_context:]
    _add(bucket, f"{prefix}_kv_cat", started)
    return {"k": k_all, "v": v_all}, k_all, v_all


def _append_slot(slot: SlotCache, k: torch.Tensor, v: torch.Tensor, bucket: dict | None, prefix: str):
    started = _mark(bucket)
    k_all, v_all = slot.append(k, v)
    _add(bucket, f"{prefix}_kv_cat", started)
    return slot, k_all, v_all


def run_attention(attn, x, positions, cache, mode: str, bucket: dict | None, prefix: str, cis=None):
    q, k, v = _project(attn, x, positions, bucket, prefix, cis)
    if _uses_slots(mode):
        cache, k_all, v_all = _append_slot(cache, k, v, bucket, prefix)
        grouped = mode == "combined"
    else:
        cache, k_all, v_all = _append_dict(cache, k, v, attn.max_context, bucket, prefix)
        grouped = mode == "grouped"
    if grouped:
        mixed = mix_grouped(q, k_all, v_all, attn, bucket, prefix)
    elif mode in ("sdp", "stack"):
        mixed = mix_sdp(q, k_all, v_all, attn, bucket, prefix)
    else:
        mixed = mix_repeated(q, k_all, v_all, attn, bucket, prefix)
    return _output(attn, mixed, bucket, prefix), cache


def _normalize(norm, x: torch.Tensor, lean: bool) -> torch.Tensor:
    if lean:
        return rms_fp32(norm, x)
    return norm(x)


def run_block(block, x, positions, cache, mode: str, bucket: dict | None, prefix: str, cis=None, lean_norm: bool = False):
    started = _mark(bucket)
    normed = _normalize(block.norm1, x, lean_norm)
    _add(bucket, f"{prefix}_norm", started)
    attn, cache = run_attention(block.attn, normed, positions, cache, mode, bucket, prefix, cis)
    started = _mark(bucket)
    x = x + attn
    _add(bucket, f"{prefix}_residual", started)
    started = _mark(bucket)
    normed = _normalize(block.norm2, x, lean_norm)
    _add(bucket, f"{prefix}_norm", started)
    started = _mark(bucket)
    x = x + block.mlp(normed)
    _add(bucket, f"{prefix}_mlp", started)
    return x, cache


def _temporal_positions(frame_index: int, lean: bool) -> torch.Tensor:
    if not lean:
        return torch.tensor([frame_index], dtype=torch.long)
    _TEMPORAL_POSITION.fill_(frame_index)
    return _TEMPORAL_POSITION


def _depth_mode(mode: str) -> str:
    if mode == "combined":
        return "grouped"
    if mode in ("prealloc", "cached_rope"):
        return "repeat"
    if mode == "stack":
        return "sdp"
    return mode


class RopeTables:
    """One cosine/sine pair per distinct position. Depth positions 0..7 never change."""

    def __init__(self, half: int = 32):
        self.half = half
        self.inv = 1.0 / (10000 ** (torch.arange(half, dtype=torch.float32) / half))
        self.depth = tuple(self._build(step) for step in range(CODEBOOKS))
        self.temporal_index = -1
        self.temporal = self.depth[0]

    def _build(self, frame_index: int) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.tensor([frame_index], dtype=torch.long)
        angles = positions.to(dtype=torch.float32)[:, None] * self.inv[None, :]
        cos = angles.cos().to(dtype=torch.float32)[None, None, :, :]
        sin = angles.sin().to(dtype=torch.float32)[None, None, :, :]
        return cos, sin

    def for_frame(self, frame_index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.temporal_index != frame_index:
            self.temporal = self._build(frame_index)
            self.temporal_index = frame_index
        return self.temporal


_ROPE_TABLES: RopeTables | None = None


def rope_tables() -> RopeTables:
    global _ROPE_TABLES
    if _ROPE_TABLES is None:
        _ROPE_TABLES = RopeTables()
    return _ROPE_TABLES


def apply_cached_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    even = x[..., 0::2]
    odd = x[..., 1::2]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return rotated.flatten(-2)


def rms_fp32(norm, x: torch.Tensor) -> torch.Tensor:
    """Same RMSNorm math when the activation is already fp32."""
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + norm.eps) * norm.weight


@torch.inference_mode()
def step_variant(
    model,
    user_ids: torch.Tensor,
    companion_ids: torch.Tensor,
    language_id: torch.Tensor,
    cache,
    frame_index: int,
    mode: str,
    profile: bool = False,
) -> tuple[StepResult, object, dict]:
    if mode not in MODES:
        raise ValueError(mode)
    bucket: dict | None = {} if profile else None
    lean = mode in ("combined", "stack")
    lean_norm = mode == "stack"
    use_rope_cache = mode in ("cached_rope", "stack")
    tables = rope_tables() if use_rope_cache else None
    started_all = time.perf_counter()
    started = _mark(bucket)
    offsets = model.code_offset.weight
    user = model.acoustic(user_ids) + offsets
    companion = model.acoustic(companion_ids) + offsets
    hidden = user.sum(dim=1) + model.role.weight[0]
    hidden = hidden + companion.sum(dim=1) + model.role.weight[1]
    hidden = hidden + model.language(language_id)
    x = hidden.unsqueeze(1)
    _add(bucket, "temporal_embed", started)
    positions = _temporal_positions(frame_index, lean)
    temporal_cis = tables.for_frame(frame_index) if tables is not None else None
    for index, block in enumerate(model.temporal):
        x, cache[index] = run_block(
            block, x, positions, cache[index], mode, bucket, "temporal", temporal_cis, lean_norm
        )
    started = _mark(bucket)
    normed = _normalize(model.temporal_norm, x[:, 0, :], lean_norm)
    user_activity = model.user_activity(normed)
    companion_activity = model.companion_activity(normed)
    turn_mode = model.turn_mode(normed)
    _add(bucket, "temporal_heads", started)
    temporal_done = time.perf_counter()

    started = _mark(bucket)
    projected = model.depth_proj(normed)
    _add(bucket, "depth_project", started)
    depth_cache = [{"k": None, "v": None} for _ in model.depth]
    previous = None
    depth_attention = _depth_mode(mode)
    if lean:
        chosen = torch.empty(normed.shape[0], CODEBOOKS, dtype=torch.long)
    else:
        chosen_steps = []
    for step in range(CODEBOOKS):
        started = _mark(bucket)
        token = projected + model.depth_step.weight[step]
        if previous is not None:
            token = token + model.depth_code(previous)
        token = token.unsqueeze(1)
        _add(bucket, "depth_token_add", started)
        positions = _DEPTH_POSITIONS[step] if lean else torch.tensor([step], dtype=torch.long)
        depth_cis = tables.depth[step] if tables is not None else None
        for index, block in enumerate(model.depth):
            token, depth_cache[index] = run_block(
                block,
                token,
                positions,
                depth_cache[index],
                depth_attention,
                bucket,
                "depth",
                depth_cis,
                lean_norm,
            )
        started = _mark(bucket)
        depth_normed = _normalize(model.depth_norm, token[:, 0, :], lean_norm)
        _add(bucket, "depth_norm", started)
        started = _mark(bucket)
        logits = torch.nn.functional.linear(depth_normed, model.depth_code.weight, model.code_bias[step])
        previous = torch.argmax(logits, dim=-1)
        _add(bucket, "depth_logits", started)
        if lean:
            chosen[:, step] = previous
        else:
            chosen_steps.append(previous)
    started = _mark(bucket)
    codes = chosen if lean else torch.stack(chosen_steps, dim=1)
    _add(bucket, "depth_stack", started)
    finished = time.perf_counter()
    result = StepResult(
        hidden=normed,
        codes=codes,
        user_activity=user_activity,
        companion_activity=companion_activity,
        turn_mode=turn_mode,
        frame_index=frame_index,
        cache_frames=cache_frames(cache, mode),
        temporal_seconds=temporal_done - started_all,
        depth_seconds=finished - temporal_done,
        total_seconds=finished - started_all,
    )
    return result, cache, bucket or {}


def compare_step(reference: StepResult, candidate: StepResult) -> dict:
    hidden_abs = max_abs(candidate.hidden, reference.hidden)
    heads = (
        max_abs(candidate.user_activity, reference.user_activity),
        max_abs(candidate.companion_activity, reference.companion_activity),
        max_abs(candidate.turn_mode, reference.turn_mode),
    )
    head_abs = max(heads)
    codes_equal = bool(torch.equal(candidate.codes, reference.codes))
    values_ok = (
        within_tolerance(candidate.hidden, reference.hidden)
        and within_tolerance(candidate.user_activity, reference.user_activity)
        and within_tolerance(candidate.companion_activity, reference.companion_activity)
        and within_tolerance(candidate.turn_mode, reference.turn_mode)
    )
    return {
        "codes_equal": codes_equal,
        "max_abs_hidden": hidden_abs,
        "max_abs_heads": head_abs,
        "within_tolerance": codes_equal and values_ok,
        "atol": EQUIV_ATOL,
        "rtol": EQUIV_RTOL,
    }


def count_aten_ops(fn) -> dict[str, int]:
    from torch.utils._python_dispatch import TorchDispatchMode

    counts: dict[str, int] = {}

    class _Counter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = func.name() if hasattr(func, "name") else str(func)
            counts[name] = counts.get(name, 0) + 1
            return func(*args, **(kwargs or {}))

    with _Counter():
        fn()
    return counts


def op_total(counts: dict[str, int], needle: str) -> int:
    return sum(value for name, value in counts.items() if needle in name)
