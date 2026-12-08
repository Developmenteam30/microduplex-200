"""Candidate C streaming wrapper.

ExperimentalDialogue has no step method and no owned KV cache.
sequence_forward is the supported whole-sequence interface. It recomputes
every position it is given and numbers those positions from zero.

TransformerBlock.forward already accepts a cache. The block-cache wrapper
below calls that existing forward. It does not add parameters, change
widths, or write a checkpoint. A fresh prefix at or below max_context matches
sequence_forward. A sliding window does not, because sequence_forward restarts
positions at zero. That difference is reported, not papered over.

Depth in sequence_forward is teacher-forced. Spoken-token generation uses
argmax over the same depth blocks, one codebook at a time, because no teacher
is authorized. Those ids are experimental model output from untrained weights.
"""

from __future__ import annotations

import inspect
import time

import torch
import torch.nn.functional as F

from microduplex.dialogue_d1 import CODEBOOKS, VOCAB, TransformerBlock
from microduplex.md023_tokens import FRAME_DEADLINE_MS, validate_sequence
from microduplex.train_forward import sequence_forward

SUPPORTED_CONTEXTS = (150, 600, 1200)


class InferenceState:
    def __init__(self, max_context: int):
        if max_context < 1:
            raise ValueError("max_context")
        self.max_context = max_context
        self.frame_index = 0
        self.cache = [{"k": None, "v": None} for _ in range(0)]
        self.previous = torch.zeros(1, CODEBOOKS, dtype=torch.long)
        self.ready = False

    def bind(self, layers: int) -> None:
        self.cache = [{"k": None, "v": None} for _ in range(layers)]
        self.ready = True

    def reset(self) -> None:
        layers = len(self.cache)
        self.frame_index = 0
        self.previous = torch.zeros(1, CODEBOOKS, dtype=torch.long)
        self.cache = [{"k": None, "v": None} for _ in range(layers)]

    def cache_frames(self) -> int:
        if not self.cache or self.cache[0]["k"] is None:
            return 0
        return int(self.cache[0]["k"].shape[2])


def architecture_facts(model) -> dict:
    parameter = next(model.parameters())
    temporal = model.temporal[0]
    depth = model.depth[0]
    block_params = inspect.signature(TransformerBlock.forward).parameters
    return {
        "class_name": type(model).__name__,
        "shape": model.shape.name,
        "parameter_count": int(model.parameter_count()),
        "parameter_dtype": str(parameter.dtype),
        "parameter_device": str(parameter.device),
        "published_step_method": hasattr(model, "step") and callable(getattr(model, "step")),
        "owned_kv_cache": hasattr(model, "cache"),
        "block_cache_parameter": "cache" in block_params,
        "supported_batch_api": "sequence_forward",
        "batch_api_recomputes_sequence": True,
        "temporal_layers": len(model.temporal),
        "temporal_width": int(temporal.attn.q.in_features),
        "temporal_heads": int(temporal.attn.heads),
        "temporal_kv_heads": int(temporal.attn.kv_heads),
        "depth_layers": len(model.depth),
        "depth_width": int(depth.attn.q.in_features),
        "depth_heads": int(depth.attn.heads),
        "depth_kv_heads": int(depth.attn.kv_heads),
        "codebooks": CODEBOOKS,
        "vocab": VOCAB,
        "parallel_codebooks": bool(model.shape.parallel_codebooks),
        "max_context": int(model.max_context),
        "depth_is_sequential_codebook_steps": True,
        "input_layout": "[batch, time, 8] user ids, companion ids, teacher codes; [batch, time] language ids",
        "output_layout": "code_logits [batch, time, 8, 1024]",
        "contexts_requested": list(SUPPORTED_CONTEXTS),
        "contexts_within_model_limit": [item for item in SUPPORTED_CONTEXTS if item <= int(model.max_context)],
        "note": "GroupedAttention.forward concatenates cached keys and values and keeps the last max_context. sequence_forward does not call that cache.",
    }


def _language(language_id: int, frames: int, device) -> torch.Tensor:
    return torch.full((1, frames), int(language_id), dtype=torch.long, device=device)


def temporal_frame(model, user_ids: torch.Tensor, companion_ids: torch.Tensor, language_id: int, state: InferenceState) -> torch.Tensor:
    """One temporal frame through the existing blocks. user_ids is [1, 8]."""
    if not state.ready:
        state.bind(len(model.temporal))
    user = model.acoustic(user_ids) + model.code_offset.weight
    companion = model.acoustic(companion_ids) + model.code_offset.weight
    hidden = user.sum(dim=1) + model.role.weight[0]
    hidden = hidden + companion.sum(dim=1) + model.role.weight[1]
    hidden = hidden + model.language(torch.tensor([language_id], dtype=torch.long, device=user_ids.device))
    token = hidden.unsqueeze(1)
    positions = torch.tensor([state.frame_index], dtype=torch.long, device=user_ids.device)
    updated = []
    for block, cache in zip(model.temporal, state.cache):
        token, cache = block(token, positions, cache)
        updated.append(cache)
    state.cache = updated
    state.frame_index += 1
    return model.temporal_norm(token[:, 0, :])


def depth_teacher_logits(model, temporal_hidden: torch.Tensor, teacher_row: torch.Tensor) -> torch.Tensor:
    from microduplex.train_forward import _depth_logits

    hidden = temporal_hidden.unsqueeze(1)
    teacher = teacher_row.view(1, 1, CODEBOOKS)
    return _depth_logits(model, hidden, teacher)


def depth_argmax_codes(model, temporal_hidden: torch.Tensor) -> torch.Tensor:
    """Eight codebook steps. Previous codebook is the argmax, not a teacher."""
    projected = model.depth_proj(temporal_hidden)
    cache = [{"k": None, "v": None} for _ in model.depth]
    previous = None
    chosen = []
    for step in range(CODEBOOKS):
        token = projected + model.depth_step.weight[step]
        if previous is not None:
            token = token + model.depth_code(previous)
        token = token.unsqueeze(1)
        positions = torch.tensor([step], dtype=torch.long, device=temporal_hidden.device)
        for index, block in enumerate(model.depth):
            token, cache[index] = block(token, positions, cache[index])
        normed = model.depth_norm(token[:, 0, :])
        logits = F.linear(normed, model.depth_code.weight, model.code_bias[step])
        previous = torch.argmax(logits, dim=-1)
        chosen.append(previous)
    return torch.stack(chosen, dim=1)


def sequence_window(model, user_ids: torch.Tensor, companion_ids: torch.Tensor, language_id: int, teacher: torch.Tensor) -> dict:
    language = _language(language_id, int(user_ids.shape[1]), user_ids.device)
    started = time.perf_counter()
    with torch.inference_mode():
        output = sequence_forward(model, user_ids, companion_ids, language, teacher)
    elapsed = time.perf_counter() - started
    return {"output": output, "seconds": elapsed, "frames": int(user_ids.shape[1]), "recomputes_full_window": True, "incremental": False}


class BlockCacheStep:
    """Frame step on the existing modules. Not a new architecture."""

    def __init__(self, model, max_context: int, language_id: int = 0):
        self.model = model
        self.language_id = language_id
        self.state = InferenceState(max_context)
        self.state.bind(len(model.temporal))
        self.model.set_max_context(max_context)

    def reset(self) -> None:
        self.state.reset()

    def step(self, user_frame: torch.Tensor) -> dict:
        user = torch.as_tensor(user_frame)
        if user.dtype != torch.long or tuple(user.shape) not in ((CODEBOOKS,), (1, CODEBOOKS)):
            raise ValueError("user frame must be long [8]")
        user = user.reshape(1, CODEBOOKS)
        started = time.perf_counter()
        with torch.inference_mode():
            hidden = temporal_frame(self.model, user, self.state.previous, self.language_id, self.state)
            codes = depth_argmax_codes(self.model, hidden)
        elapsed = time.perf_counter() - started
        self.state.previous = codes.detach().to(dtype=torch.long)
        return {
            "codes": codes.view(CODEBOOKS).detach(),
            "seconds": elapsed,
            "frame_index": self.state.frame_index - 1,
            "cache_frames": self.state.cache_frames(),
            "incremental": True,
            "recomputes_full_window": False,
            "deadline_ms": FRAME_DEADLINE_MS,
            "deadline_miss": elapsed * 1000.0 > FRAME_DEADLINE_MS,
            "natural_speech": False,
            "trained": False,
        }


def cache_matches_sequence(model, frames: int = 4, max_context: int | None = None) -> dict:
    """Compare a fresh prefix. This does not change weights."""
    limit = int(model.max_context if max_context is None else max_context)
    model.set_max_context(limit)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20261208)
    user = torch.randint(0, VOCAB, (1, frames, CODEBOOKS), generator=generator)
    companion = torch.randint(0, VOCAB, (1, frames, CODEBOOKS), generator=generator)
    teacher = torch.randint(0, VOCAB, (1, frames, CODEBOOKS), generator=generator)
    state = InferenceState(limit)
    state.bind(len(model.temporal))
    hiddens = []
    logits = []
    with torch.inference_mode():
        for index in range(frames):
            hidden = temporal_frame(model, user[:, index, :], companion[:, index, :], 0, state)
            hiddens.append(hidden)
            logits.append(depth_teacher_logits(model, hidden, teacher[:, index, :]))
        batched = sequence_forward(model, user, companion, _language(0, frames, user.device), teacher)
    hidden_stack = torch.stack(hiddens, dim=1)
    logit_stack = torch.cat(logits, dim=1)
    hidden_error = float((hidden_stack - batched["hidden"]).abs().max())
    logit_error = float((logit_stack - batched["code_logits"]).abs().max())
    return {
        "frames": frames,
        "max_context": limit,
        "hidden_max_abs": hidden_error,
        "teacher_forced_logit_max_abs": logit_error,
        "matches": hidden_error < 1e-4 and logit_error < 1e-4,
        "scope": "fresh prefix that starts at frame 0 and does not slide the window",
        "sequence_positions": "0..frames-1 inside the tensor",
        "cache_positions": "running frame index",
    }


def whole_sequence(model, frames: int, language_id: int = 0) -> dict:
    report = validate_sequence(torch.zeros(1, frames, CODEBOOKS, dtype=torch.long))
    if frames < 1 or frames > int(model.max_context):
        raise ValueError("frames outside the configured context")
    user = torch.zeros(1, frames, CODEBOOKS, dtype=torch.long)
    companion = torch.zeros(1, frames, CODEBOOKS, dtype=torch.long)
    teacher = torch.zeros(1, frames, CODEBOOKS, dtype=torch.long)
    window = sequence_window(model, user, companion, language_id, teacher)
    logits = window["output"]["code_logits"]
    chosen = torch.argmax(logits, dim=-1)
    return {
        "frames": frames,
        "tokens": frames * CODEBOOKS,
        "seconds": window["seconds"],
        "milliseconds": window["seconds"] * 1000.0,
        "code_logits_shape": list(logits.shape),
        "codebooks": int(logits.shape[-2]),
        "incremental": False,
        "recomputes_full_window": True,
        "complete_frame_latency": False,
        "natural_speech": False,
        "trained": False,
        "input_ok": report["ok"],
        "output_in_range": bool(int(chosen.min()) >= 0 and int(chosen.max()) < VOCAB),
    }
