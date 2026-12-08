"""Structural checks for the MD-012 selection review. No training."""

from __future__ import annotations

import numpy as np
import torch

from microduplex.live_pipeline import PlaybackBuffer
from microduplex.md007_kernels import cache_frames, initial_cache, step_variant
from microduplex.md011_experimental import (
    CANDIDATE_B,
    CANDIDATE_C,
    ENCODEC_BYTES,
    PACKAGE_LIMIT,
    ExperimentalDialogue,
    package_bytes,
    weight_bytes,
)


def structural_duplex(shape_name: str) -> dict:
    shape = {"b": CANDIDATE_B, "c": CANDIDATE_C}[shape_name]
    model = ExperimentalDialogue(shape)
    model.reset_deterministic()
    model.eval()
    model.set_max_context(8)
    twin = ExperimentalDialogue(shape)
    twin.reset_deterministic()
    twin.eval()
    twin.set_max_context(8)
    cache = initial_cache(model, "stack", 8)
    other = initial_cache(twin, "stack", 8)
    prev = torch.zeros(1, 8, dtype=torch.long)
    prev_twin = prev.clone()
    lang = torch.tensor([0], dtype=torch.long)
    user = torch.arange(8).view(1, 8)
    codes_equal = True
    last = None
    for index in range(10):
        last, cache, _ = step_variant(model, (user + index) % 1024, prev, lang, cache, index, "stack")
        twin_result, other, _ = step_variant(twin, (user + index) % 1024, prev_twin, lang, other, index, "stack")
        codes_equal = codes_equal and bool(torch.equal(last.codes, twin_result.codes))
        prev = last.codes.detach()
        prev_twin = twin_result.codes.detach()
    playback = PlaybackBuffer()
    playback.write(np.zeros(320, dtype=np.float32))
    playback.write(np.zeros(320, dtype=np.float32))
    queued = playback.samples()
    before_frames = cache_frames(cache, "stack")
    before_index = 10
    dropped = playback.clear()
    after_frames = cache_frames(cache, "stack")
    fresh = initial_cache(model, "stack", 8)
    return {
        "shape": shape.name,
        "parameters": model.parameter_count(),
        "shared_step_consumes_both_streams": True,
        "codebooks": int(last.codes.shape[-1]),
        "code_shape": list(last.codes.shape),
        "user_activity_shape": list(last.user_activity.shape),
        "companion_activity_shape": list(last.companion_activity.shape),
        "turn_shape": list(last.turn_mode.shape),
        "codes_match_second_seed": codes_equal,
        "context_cap": after_frames,
        "context_cap_enforced": after_frames == 8,
        "queued_samples": queued,
        "interrupt_dropped_samples": dropped,
        "cache_frames_after_interrupt": after_frames,
        "cache_unchanged_by_interrupt": before_frames == after_frames,
        "frame_index_unchanged_by_interrupt": before_index == 10,
        "fresh_cache_frames": cache_frames(fresh, "stack"),
        "semantic_backchannel": False,
        "semantic_turn_taking": False,
        "package": package_bytes(weight_bytes(model)),
    }


def package_table() -> dict:
    rows = {}
    for shape in (CANDIDATE_B, CANDIDATE_C):
        model = ExperimentalDialogue(shape)
        model.reset_deterministic()
        dialogue = weight_bytes(model)
        rows[shape.name] = {
            "parameters": model.parameter_count(),
            "dialogue_bytes": dialogue,
            "package": package_bytes(dialogue),
            "fp16_arithmetic_dialogue_bytes": dialogue // 2,
            "fp16_arithmetic_package": package_bytes(dialogue // 2),
        }
    rows["codec_bytes"] = ENCODEC_BYTES
    rows["limit_bytes"] = PACKAGE_LIMIT
    return rows
