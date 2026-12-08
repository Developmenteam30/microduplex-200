"""Frame-synchronous d1 dialogue step.

The weights are an untrained deterministic initializer so a forward pass can be
timed. Nothing here is a trained checkpoint, and nothing is written to disk.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
from torch import nn

EXPECTED_PARAMETERS = 26_114_816
MAX_CONTEXT = 1_200
CODEBOOKS = 8
VOCAB = 1_024
INIT_SEED = 20261203

# A MAC is one multiply-accumulate. Counting the multiply and the add as two
# FLOPs is a different convention. MD-005 applied the attention term once per
# frame. The count below applies it once per layer. That is an accounting
# correction. The d1 shapes are unchanged.
MD005_MACS_PER_SECOND = 2_771_865_600


def theoretical_macs(context: int, depth_attention: str = "fixed8") -> dict:
    """MAC estimate for one complete frame at a fixed temporal context."""
    d, kv, ff, layers = 512, 256, 1408, 8
    temporal_linear = layers * (2 * d * d + 2 * d * kv + 3 * d * ff)
    temporal_linear += 512 * 2 + 512 * 2 + 512 * 4  # label heads
    temporal_linear += 512 * 256  # depth projection, once per frame
    temporal_attention = layers * (2 * d * context)
    dd, dkv, dff, dlayers = 256, 128, 768, 2
    depth_linear_step = dlayers * (2 * dd * dd + 2 * dd * dkv + 3 * dd * dff)
    depth_linear = 8 * depth_linear_step
    if depth_attention == "fixed8":
        depth_attention_one_layer = 8 * (2 * dd * 8)
    elif depth_attention == "causal":
        depth_attention_one_layer = 2 * dd * sum(range(1, 9))
    else:
        raise ValueError(depth_attention)
    depth_attention_total = dlayers * depth_attention_one_layer
    total = temporal_linear + temporal_attention + depth_linear + depth_attention_total
    return {
        "convention": "1 MAC = one multiply-accumulate. Not FLOPs.",
        "temporal_linear": temporal_linear,
        "temporal_attention": temporal_attention,
        "temporal_frame": temporal_linear + temporal_attention,
        "depth_linear_per_step": depth_linear_step,
        "depth_linear": depth_linear,
        "depth_attention": depth_attention_total,
        "depth_attention_total": depth_attention_total,
        "depth_eight_steps": depth_linear + depth_attention_total,
        "frame": total,
        "per_second_at_75hz": total * 75,
        "depth_attention_mode": depth_attention,
    }


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


def apply_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of channels. x is [batch, heads, time, dim]."""
    dim = x.shape[-1]
    half = dim // 2
    inv = 1.0 / (10000 ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
    angles = positions.to(dtype=torch.float32)[:, None] * inv[None, :]
    cos = angles.cos().to(dtype=x.dtype)[None, None, :, :]
    sin = angles.sin().to(dtype=x.dtype)[None, None, :, :]
    even = x[..., 0::2]
    odd = x[..., 1::2]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return rotated.flatten(-2)


class GroupedAttention(nn.Module):
    def __init__(self, width: int, heads: int, kv_heads: int, max_context: int):
        super().__init__()
        if width % heads != 0:
            raise ValueError("width must divide across query heads")
        if heads % kv_heads != 0:
            raise ValueError("query heads must divide across KV heads")
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads
        self.max_context = max_context
        self.q = nn.Linear(width, heads * self.head_dim, bias=False)
        self.k = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.o = nn.Linear(heads * self.head_dim, width, bias=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, cache: dict) -> tuple[torch.Tensor, dict]:
        batch = x.shape[0]
        q = self.q(x).view(batch, -1, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(batch, -1, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(batch, -1, self.kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, positions)
        k = apply_rope(k, positions)
        if cache["k"] is None:
            k_all, v_all = k, v
        else:
            k_all = torch.cat((cache["k"], k), dim=2)
            v_all = torch.cat((cache["v"], v), dim=2)
        if k_all.shape[2] > self.max_context:
            k_all = k_all[:, :, -self.max_context :]
            v_all = v_all[:, :, -self.max_context :]
        repeat = self.heads // self.kv_heads
        k_rep = k_all.repeat_interleave(repeat, dim=1)
        v_rep = v_all.repeat_interleave(repeat, dim=1)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k_rep.transpose(-2, -1)) * scale
        mixed = torch.matmul(torch.softmax(scores, dim=-1), v_rep)
        mixed = mixed.transpose(1, 2).contiguous().view(batch, -1, self.heads * self.head_dim)
        return self.o(mixed), {"k": k_all, "v": v_all}


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(torch.nn.functional.silu(self.gate(x)) * self.up(x))


class TransformerBlock(nn.Module):
    def __init__(self, width: int, heads: int, kv_heads: int, hidden: int, max_context: int):
        super().__init__()
        self.norm1 = RMSNorm(width)
        self.attn = GroupedAttention(width, heads, kv_heads, max_context)
        self.norm2 = RMSNorm(width)
        self.mlp = SwiGLU(width, hidden)

    def set_max_context(self, max_context: int) -> None:
        self.attn.max_context = max_context

    def forward(self, x: torch.Tensor, positions: torch.Tensor, cache: dict) -> tuple[torch.Tensor, dict]:
        attn, cache = self.attn(self.norm1(x), positions, cache)
        x = x + attn
        x = x + self.mlp(self.norm2(x))
        return x, cache


@dataclass
class StepResult:
    hidden: torch.Tensor
    codes: torch.Tensor
    user_activity: torch.Tensor
    companion_activity: torch.Tensor
    turn_mode: torch.Tensor
    frame_index: int
    cache_frames: int
    temporal_seconds: float
    depth_seconds: float
    total_seconds: float


class DialogueD1(nn.Module):
    """One joint frame, then eight coarse-to-fine companion codebook steps."""

    def __init__(self, max_context: int = MAX_CONTEXT):
        super().__init__()
        self.max_context = max_context
        self.acoustic = nn.Embedding(VOCAB, 512)
        self.code_offset = nn.Embedding(CODEBOOKS, 512)
        self.role = nn.Embedding(2, 512)
        self.language = nn.Embedding(4, 512)
        self.temporal = nn.ModuleList(
            TransformerBlock(512, 8, 4, 1408, max_context) for _ in range(8)
        )
        self.temporal_norm = RMSNorm(512)
        self.user_activity = nn.Linear(512, 2, bias=False)
        self.companion_activity = nn.Linear(512, 2, bias=False)
        self.turn_mode = nn.Linear(512, 4, bias=False)
        self.depth_proj = nn.Linear(512, 256, bias=False)
        self.depth_code = nn.Embedding(VOCAB, 256)
        self.depth_step = nn.Embedding(CODEBOOKS, 256)
        self.depth = nn.ModuleList(
            TransformerBlock(256, 4, 2, 768, CODEBOOKS) for _ in range(2)
        )
        self.depth_norm = RMSNorm(256)
        self.code_bias = nn.Parameter(torch.zeros(CODEBOOKS, VOCAB))
        self.cache = self.empty_cache()
        self.frame_index = 0
        count = sum(param.numel() for param in self.parameters())
        if count != EXPECTED_PARAMETERS:
            raise RuntimeError(f"d1 parameter count is {count}, expected {EXPECTED_PARAMETERS}")

    def empty_cache(self) -> list[dict]:
        return [{"k": None, "v": None} for _ in self.temporal]

    def set_max_context(self, max_context: int) -> None:
        self.max_context = max_context
        for block in self.temporal:
            block.set_max_context(max_context)

    def reset_state(self) -> None:
        self.cache = self.empty_cache()
        self.frame_index = 0

    def reset_deterministic(self, seed: int = INIT_SEED) -> None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        with torch.no_grad():
            for param in self.parameters():
                drawn = torch.randn(param.shape, generator=generator, dtype=torch.float32)
                param.copy_(drawn.mul_(0.02))
        self.reset_state()

    def parameter_breakdown(self) -> dict[str, int]:
        def count(module: nn.Module) -> int:
            return sum(param.numel() for param in module.parameters())

        temporal_stack = sum(count(block) for block in self.temporal)
        depth_stack = sum(count(block) for block in self.depth)
        parts = {
            "temporal_stack": temporal_stack,
            "temporal_acoustic": count(self.acoustic),
            "temporal_codebook_offsets": count(self.code_offset),
            "roles": count(self.role),
            "language": count(self.language),
            "temporal_final_norm": count(self.temporal_norm),
            "user_activity": count(self.user_activity),
            "companion_activity": count(self.companion_activity),
            "turn_mode": count(self.turn_mode),
            "depth_projection": count(self.depth_proj),
            "depth_stack": depth_stack,
            "depth_acoustic_tied_output": count(self.depth_code),
            "depth_step": count(self.depth_step),
            "depth_final_norm": count(self.depth_norm),
            "codebook_biases": self.code_bias.numel(),
        }
        parts["total"] = sum(parts.values())
        return parts

    def cache_frames(self) -> int:
        key = self.cache[0]["k"]
        return 0 if key is None else int(key.shape[2])

    def cache_bytes(self) -> int:
        total = 0
        for layer in self.cache:
            for name in ("k", "v"):
                tensor = layer[name]
                if tensor is not None:
                    total += tensor.numel() * tensor.element_size()
        return total

    @torch.inference_mode()
    def temporal_step(
        self,
        user_ids: torch.Tensor,
        companion_ids: torch.Tensor,
        language_id: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        offsets = self.code_offset.weight
        user = self.acoustic(user_ids) + offsets
        companion = self.acoustic(companion_ids) + offsets
        hidden = user.sum(dim=1) + self.role.weight[0]
        hidden = hidden + companion.sum(dim=1) + self.role.weight[1]
        hidden = hidden + self.language(language_id)
        x = hidden.unsqueeze(1)
        positions = torch.tensor([self.frame_index], dtype=torch.long)
        cache = self.cache
        for index, block in enumerate(self.temporal):
            x, cache[index] = block(x, positions, cache[index])
        self.cache = cache
        self.frame_index += 1
        normed = self.temporal_norm(x[:, 0, :])
        heads = {
            "user_activity": self.user_activity(normed),
            "companion_activity": self.companion_activity(normed),
            "turn_mode": self.turn_mode(normed),
        }
        return normed, heads

    @torch.inference_mode()
    def depth_codes(self, temporal_hidden: torch.Tensor) -> torch.Tensor:
        projected = self.depth_proj(temporal_hidden)
        cache = [{"k": None, "v": None} for _ in self.depth]
        previous = None
        chosen = []
        for step in range(CODEBOOKS):
            x = projected + self.depth_step.weight[step]
            if previous is not None:
                x = x + self.depth_code(previous)
            x = x.unsqueeze(1)
            positions = torch.tensor([step], dtype=torch.long)
            for index, block in enumerate(self.depth):
                x, cache[index] = block(x, positions, cache[index])
            normed = self.depth_norm(x[:, 0, :])
            logits = torch.nn.functional.linear(normed, self.depth_code.weight, self.code_bias[step])
            previous = torch.argmax(logits, dim=-1)
            chosen.append(previous)
        return torch.stack(chosen, dim=1)

    @torch.inference_mode()
    def step(
        self,
        user_ids: torch.Tensor,
        companion_ids: torch.Tensor,
        language_id: torch.Tensor,
    ) -> StepResult:
        t0 = time.perf_counter()
        hidden, heads = self.temporal_step(user_ids, companion_ids, language_id)
        t1 = time.perf_counter()
        codes = self.depth_codes(hidden)
        t2 = time.perf_counter()
        return StepResult(
            hidden=hidden,
            codes=codes,
            user_activity=heads["user_activity"],
            companion_activity=heads["companion_activity"],
            turn_mode=heads["turn_mode"],
            frame_index=self.frame_index - 1,
            cache_frames=self.cache_frames(),
            temporal_seconds=t1 - t0,
            depth_seconds=t2 - t1,
            total_seconds=t2 - t0,
        )
