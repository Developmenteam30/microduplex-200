"""Causal finite-scalar-quantization codec.

The quantizer has no embedding table. Each latent channel is scaled into a
fixed number of bins and rounded. Gradients use a straight-through estimator.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from microduplex.codec.model import CausalConv1d, ResidualUnit

SAMPLE_RATE = 24000
STRIDES = (4, 5, 6, 4)
HOP = 1
for _stride in STRIDES:
    HOP *= _stride
WIDTH = 32
LEVELS = (7, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5)
LATENT_DIM = len(LEVELS)


def _schedule(width: int, depth: int) -> list[int]:
    channels = [width]
    for index in range(depth):
        channels.append(min(width * (2 ** (index + 1)), width * 8))
    return channels


class FiniteScalarQuantizer(nn.Module):
    """Round each channel onto its own fixed grid. There is no codebook."""

    def __init__(self, levels: tuple[int, ...] = LEVELS):
        super().__init__()
        self.levels = tuple(int(level) for level in levels)
        if any(level % 2 == 0 for level in self.levels):
            raise ValueError("FSQ levels are odd so each code maps back to its rounded bin")
        grid = torch.tensor(self.levels, dtype=torch.float32).view(1, -1, 1)
        self.register_buffer("grid", grid, persistent=False)

    def forward(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        half = (self.grid - 1) * 0.5
        bounded = torch.tanh(latent) * half
        rounded = torch.round(bounded)
        straight = bounded + (rounded - bounded).detach()
        codes = torch.round(rounded + half).to(dtype=torch.int64)
        return straight / half, codes

    def dequantize(self, codes: torch.Tensor) -> torch.Tensor:
        half = (self.grid - 1) * 0.5
        return (codes.to(dtype=self.grid.dtype) - half) / half


class FSQEncoder(nn.Module):
    def __init__(self, width: int = WIDTH):
        super().__init__()
        channels = _schedule(width, len(STRIDES))
        layers: list[nn.Module] = [CausalConv1d(1, channels[0], 7)]
        for index, stride in enumerate(STRIDES):
            incoming = channels[index]
            outgoing = channels[index + 1]
            for dilation in (1, 3):
                layers.append(ResidualUnit(incoming, dilation))
            layers.append(nn.ELU())
            layers.append(CausalConv1d(incoming, outgoing, stride * 2, stride=stride))
        layers.append(nn.ELU())
        layers.append(CausalConv1d(channels[-1], LATENT_DIM, 3))
        self.layers = nn.Sequential(*layers)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.layers(waveform)


class FSQDecoder(nn.Module):
    def __init__(self, width: int = WIDTH):
        super().__init__()
        channels = list(reversed(_schedule(width, len(STRIDES))))
        self.input = nn.Sequential(CausalConv1d(LATENT_DIM, channels[0], 3), nn.ELU())
        blocks = []
        strides = []
        for index, stride in enumerate(reversed(STRIDES)):
            incoming = channels[index]
            outgoing = channels[index + 1] if index + 1 < len(channels) else width
            blocks.append(
                nn.ModuleDict(
                    {
                        "smooth": CausalConv1d(incoming, outgoing, stride * 2),
                        "res0": ResidualUnit(outgoing, 1),
                        "res1": ResidualUnit(outgoing, 3),
                    }
                )
            )
            strides.append(stride)
        self.blocks = nn.ModuleList(blocks)
        self.strides = strides
        self.output = nn.Sequential(nn.ELU(), CausalConv1d(width, 1, 7))

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        hidden = self.input(latent)
        for stride, block in zip(self.strides, self.blocks):
            hidden = hidden.repeat_interleave(stride, dim=-1)
            hidden = block["smooth"](hidden)
            hidden = block["res0"](hidden)
            hidden = block["res1"](hidden)
        return torch.tanh(self.output(hidden))


class FSQCodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = FSQEncoder()
        self.quantizer = FiniteScalarQuantizer()
        self.decoder = FSQDecoder()

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        frames = waveform.shape[-1] // HOP
        trimmed = waveform[..., : frames * HOP]
        latent = self.encoder(trimmed)[..., :frames]
        quantized, codes = self.quantizer(latent)
        reconstructed = self.decoder(quantized)[..., : frames * HOP]
        self.last_codes = codes.detach()
        self.last_latent = latent.detach()
        return reconstructed, codes

    def encode_frames(self, waveform: torch.Tensor) -> torch.Tensor:
        frames = waveform.shape[-1] // HOP
        latent = self.encoder(waveform[..., : frames * HOP])[..., :frames]
        _quantized, codes = self.quantizer(latent)
        return codes

    def decode_frames(self, codes: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.quantizer.dequantize(codes))[..., : codes.shape[-1] * HOP]


def receptive_field_samples() -> int:
    field = 1
    jump = 1
    field = field + (7 - 1) * jump
    for stride in STRIDES:
        for dilation in (1, 3):
            field = field + (3 - 1) * dilation * jump
        field = field + (stride * 2 - 1) * jump
        jump *= stride
    field = field + (3 - 1) * jump
    return field


def architecture_summary() -> dict:
    codec = FSQCodec()
    parameters = sum(parameter.numel() for parameter in codec.parameters())
    bits = sum(math.log2(level) for level in LEVELS)
    return {
        "sample_rate": SAMPLE_RATE,
        "strides": list(STRIDES),
        "hop_samples": HOP,
        "frame_seconds": HOP / SAMPLE_RATE,
        "frame_rate_hz": SAMPLE_RATE / HOP,
        "latent_dimensions": LATENT_DIM,
        "levels": list(LEVELS),
        "bits_per_frame": bits,
        "scalar_tokens_per_second": LATENT_DIM * SAMPLE_RATE / HOP,
        "receptive_field_samples": receptive_field_samples(),
        "algorithmic_latency_seconds": HOP / SAMPLE_RATE,
        "quantizer_parameters": sum(parameter.numel() for parameter in codec.quantizer.parameters()),
        "parameters": parameters,
        "quantizer": "finite_scalar_quantization",
        "embedding_table": False,
        "output_activation": "tanh",
    }


def stream_roundtrip(model: FSQCodec, waveform: torch.Tensor) -> torch.Tensor:
    """Encode one hop at a time. The decoder rereads codes already produced."""
    frames = waveform.shape[-1] // HOP
    cache_samples = receptive_field_samples()
    cache = waveform.new_zeros(waveform.shape[0], 1, cache_samples)
    produced = []
    pieces = []
    for index in range(frames):
        chunk = waveform[..., index * HOP : (index + 1) * HOP]
        window = torch.cat([cache, chunk], dim=-1)
        codes = model.encode_frames(window)[..., -1:]
        produced.append(codes)
        audio = model.decode_frames(torch.cat(produced, dim=-1))
        pieces.append(audio[..., -HOP:])
        cache = window[..., -cache_samples:]
    return torch.cat(pieces, dim=-1)
