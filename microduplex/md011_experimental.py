"""Experimental dialogue shapes for MD-011. The frozen d1 class is not modified."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from microduplex.dialogue_d1 import (
    CODEBOOKS,
    INIT_SEED,
    MAX_CONTEXT,
    VOCAB,
    RMSNorm,
    TransformerBlock,
    theoretical_macs,
)

PACKAGE_LIMIT = 200_000_000
ENCODEC_BYTES = 93_171_529
FRAME_HZ = 75


@dataclass(frozen=True)
class Shape:
    name: str
    temporal_layers: int
    temporal_width: int
    temporal_heads: int
    temporal_kv: int
    temporal_ff: int
    depth_layers: int
    depth_width: int
    depth_heads: int
    depth_kv: int
    depth_ff: int
    parallel_codebooks: bool = False


D1 = Shape("d1", 8, 512, 8, 4, 1408, 2, 256, 4, 2, 768)
CANDIDATE_B = Shape("b_reduced_temporal", 4, 384, 6, 2, 1024, 2, 256, 4, 2, 768)
CANDIDATE_C = Shape("c_compact", 4, 256, 4, 2, 768, 2, 128, 2, 1, 384)
CANDIDATES = (D1, CANDIDATE_B, CANDIDATE_C)


def macs(shape: Shape, context: int) -> dict:
    """Same MAC convention as theoretical_macs. Lookups are not multiply-accumulates."""
    if shape.parallel_codebooks:
        raise ValueError("parallel codebook prediction is not a measured schedule")
    width = shape.temporal_width
    kv_width = shape.temporal_kv * (width // shape.temporal_heads)
    layers = shape.temporal_layers
    temporal_linear = layers * (2 * width * width + 2 * width * kv_width + 3 * width * shape.temporal_ff)
    temporal_linear += width * 2 + width * 2 + width * 4
    temporal_linear += width * shape.depth_width
    temporal_attention = layers * (2 * width * context)
    depth = shape.depth_width
    depth_kv = shape.depth_kv * (depth // shape.depth_heads)
    step = shape.depth_layers * (2 * depth * depth + 2 * depth * depth_kv + 3 * depth * shape.depth_ff)
    depth_linear = CODEBOOKS * step
    depth_attention = shape.depth_layers * (CODEBOOKS * (2 * depth * CODEBOOKS))
    frame = temporal_linear + temporal_attention + depth_linear + depth_attention
    return {
        "convention": "1 MAC = one multiply-accumulate. Not FLOPs. Embeddings are excluded.",
        "temporal_linear": temporal_linear,
        "temporal_attention": temporal_attention,
        "depth_linear": depth_linear,
        "depth_attention": depth_attention,
        "frame": frame,
        "per_second_at_75hz": frame * FRAME_HZ,
        "codebooks": CODEBOOKS,
    }


def kv_bytes(shape: Shape, context: int, dtype_bytes: int = 4) -> dict:
    head = shape.temporal_width // shape.temporal_heads
    temporal = shape.temporal_layers * 2 * shape.temporal_kv * context * head * dtype_bytes
    depth_head = shape.depth_width // shape.depth_heads
    depth = shape.depth_layers * 2 * shape.depth_kv * CODEBOOKS * depth_head * dtype_bytes
    return {"temporal": temporal, "depth_frame": depth, "total": temporal + depth}


def package_bytes(dialogue_bytes: int, extra_bytes: int = 0, codec_bytes: int = ENCODEC_BYTES) -> dict:
    total = int(codec_bytes) + int(dialogue_bytes) + int(extra_bytes)
    remaining = PACKAGE_LIMIT - total
    return {
        "codec_bytes": int(codec_bytes),
        "dialogue_bytes": int(dialogue_bytes),
        "extra_bytes": int(extra_bytes),
        "total_bytes": total,
        "remaining_bytes": remaining,
        "within_limit": total < PACKAGE_LIMIT,
    }


def weight_bytes(model: nn.Module) -> int:
    total = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        total += tensor.numel() * tensor.element_size()
    return int(total)


class ExperimentalDialogue(nn.Module):
    """Same block types as d1, with a caller-selected shape. Eight codebooks stay sequential."""

    def __init__(self, shape: Shape, max_context: int = MAX_CONTEXT):
        super().__init__()
        if shape.temporal_width % shape.temporal_heads or shape.temporal_heads % shape.temporal_kv:
            raise ValueError("temporal heads do not divide")
        if shape.depth_width % shape.depth_heads or shape.depth_heads % shape.depth_kv:
            raise ValueError("depth heads do not divide")
        self.shape = shape
        self.max_context = max_context
        width = shape.temporal_width
        depth = shape.depth_width
        self.acoustic = nn.Embedding(VOCAB, width)
        self.code_offset = nn.Embedding(CODEBOOKS, width)
        self.role = nn.Embedding(2, width)
        self.language = nn.Embedding(4, width)
        self.temporal = nn.ModuleList(
            TransformerBlock(width, shape.temporal_heads, shape.temporal_kv, shape.temporal_ff, max_context)
            for _ in range(shape.temporal_layers)
        )
        self.temporal_norm = RMSNorm(width)
        self.user_activity = nn.Linear(width, 2, bias=False)
        self.companion_activity = nn.Linear(width, 2, bias=False)
        self.turn_mode = nn.Linear(width, 4, bias=False)
        self.depth_proj = nn.Linear(width, depth, bias=False)
        self.depth_code = nn.Embedding(VOCAB, depth)
        self.depth_step = nn.Embedding(CODEBOOKS, depth)
        self.depth = nn.ModuleList(
            TransformerBlock(depth, shape.depth_heads, shape.depth_kv, shape.depth_ff, CODEBOOKS)
            for _ in range(shape.depth_layers)
        )
        self.depth_norm = RMSNorm(depth)
        self.code_bias = nn.Parameter(torch.zeros(CODEBOOKS, VOCAB))

    def set_max_context(self, max_context: int) -> None:
        self.max_context = max_context
        for block in self.temporal:
            block.set_max_context(max_context)

    def reset_deterministic(self, seed: int = INIT_SEED) -> None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        with torch.no_grad():
            for parameter in self.parameters():
                drawn = torch.randn(parameter.shape, generator=generator, dtype=torch.float32)
                parameter.copy_(drawn.mul_(0.02))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def d1_macs_match(context: int = 600) -> bool:
    expected = theoretical_macs(context)
    actual = macs(D1, context)
    return actual["frame"] == expected["frame"] and actual["per_second_at_75hz"] == expected["per_second_at_75hz"]
