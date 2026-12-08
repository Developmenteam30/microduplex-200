"""PyTorch build of the MD-003 causal codec. Importing this module requires torch."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from microduplex.codec.size import (
    CODEBOOK_SIZE,
    CODEBOOKS,
    HOP,
    LATENT,
    SAMPLE_RATE,
    STRIDES,
    conv_params,
    decoder_param_count,
    encoder_param_count,
    quantizer_param_count,
    receptive_field_samples,
)


class CausalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel: int, stride: int = 1, dilation: int = 1):
        super().__init__()
        self.left = (kernel - 1) * dilation
        self.stride = stride
        self.conv = nn.Conv1d(in_channels, out_channels, kernel, stride=stride, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left, 0)))


class ResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ELU(),
            CausalConv1d(channels, channels, 3, dilation=dilation),
            nn.ELU(),
            CausalConv1d(channels, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


def _schedule(width: int, depth: int) -> list[int]:
    channels = [width]
    for index in range(depth):
        channels.append(min(width * (2 ** (index + 1)), width * 8))
    return channels


class Encoder(nn.Module):
    def __init__(self, width: int):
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
        layers.append(CausalConv1d(channels[-1], LATENT, 3))
        self.layers = nn.Sequential(*layers)
        self.width = width

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.layers(waveform)


class Decoder(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        channels = list(reversed(_schedule(width, len(STRIDES))))
        self.input = nn.Sequential(CausalConv1d(LATENT, channels[0], 3), nn.ELU())
        blocks = []
        widths = []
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
            widths.append(stride)
        self.blocks = nn.ModuleList(blocks)
        self.strides = widths
        self.output = nn.Sequential(nn.ELU(), CausalConv1d(width, 1, 7))

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        hidden = self.input(latent)
        for stride, block in zip(self.strides, self.blocks):
            hidden = hidden.repeat_interleave(stride, dim=-1)
            hidden = block["smooth"](hidden)
            hidden = block["res0"](hidden)
            hidden = block["res1"](hidden)
        return self.output(hidden)


class ResidualVectorQuantizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.codebooks = nn.ModuleList(
            [nn.Embedding(CODEBOOK_SIZE, LATENT) for _ in range(CODEBOOKS)]
        )
        for book in self.codebooks:
            nn.init.uniform_(book.weight, -1.0 / CODEBOOK_SIZE, 1.0 / CODEBOOK_SIZE)

    def forward(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual = latent
        quantized = torch.zeros_like(latent)
        indices = []
        stage_residuals = []
        loss = latent.new_zeros(())
        for book in self.codebooks:
            stage_residuals.append(residual.detach())
            flat = residual.transpose(1, 2).reshape(-1, LATENT)
            distance = (
                flat.pow(2).sum(1, keepdim=True)
                - 2 * flat @ book.weight.t()
                + book.weight.pow(2).sum(1)
            )
            index = distance.argmin(dim=1)
            chosen = book(index).view(latent.shape[0], latent.shape[-1], LATENT).transpose(1, 2)
            quantized = quantized + chosen
            loss = loss + F.mse_loss(chosen, residual.detach())
            loss = loss + 0.25 * F.mse_loss(residual, chosen.detach())
            residual = residual - chosen.detach()
            indices.append(index.view(latent.shape[0], latent.shape[-1]))
        straight = latent + (quantized - latent).detach()
        stacked = torch.stack(indices, dim=1)
        self.last_stage_residuals = stage_residuals
        self.last_indices = stacked.detach()
        return straight, stacked, loss


class StreamCodec(nn.Module):
    def __init__(self, encoder_width: int, decoder_width: int):
        super().__init__()
        self.encoder = Encoder(encoder_width)
        self.decoder = Decoder(decoder_width)
        self.quantizer = ResidualVectorQuantizer()
        self.encoder_width = encoder_width
        self.decoder_width = decoder_width

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        frames = waveform.shape[-1] // HOP
        trimmed = waveform[..., : frames * HOP]
        latent = self.encoder(trimmed)
        latent = latent[..., :frames]
        quantized, _indices, vq_loss = self.quantizer(latent)
        reconstructed = self.decoder(quantized)[..., : frames * HOP]
        return reconstructed, vq_loss

    def encode_frames(self, waveform: torch.Tensor) -> torch.Tensor:
        frames = waveform.shape[-1] // HOP
        latent = self.encoder(waveform[..., : frames * HOP])[..., :frames]
        _quantized, indices, _loss = self.quantizer(latent)
        return indices

    def decode_frames(self, indices: torch.Tensor) -> torch.Tensor:
        quantized = torch.zeros(indices.shape[0], LATENT, indices.shape[-1], device=indices.device)
        for codebook_index, book in enumerate(self.quantizer.codebooks):
            chosen = book(indices[:, codebook_index])
            quantized = quantized + chosen.transpose(1, 2)
        return self.decoder(quantized)[..., : indices.shape[-1] * HOP]


def module_conv_count(module: nn.Module) -> int:
    return sum(conv_params(layer.conv.in_channels, layer.conv.out_channels, layer.conv.kernel_size[0]) for layer in module.modules() if isinstance(layer, CausalConv1d))


def build_codec(variant: dict) -> StreamCodec:
    model = StreamCodec(variant["encoder_width"], variant["decoder_width"])
    encoder_actual = sum(parameter.numel() for parameter in model.encoder.parameters())
    decoder_actual = sum(parameter.numel() for parameter in model.decoder.parameters())
    quantizer_actual = sum(parameter.numel() for parameter in model.quantizer.parameters())
    if encoder_actual != encoder_param_count(variant["encoder_width"]):
        raise RuntimeError(f"Encoder count drift {encoder_actual}")
    if decoder_actual != decoder_param_count(variant["decoder_width"]):
        raise RuntimeError(f"Decoder count drift {decoder_actual}")
    if quantizer_actual != quantizer_param_count():
        raise RuntimeError(f"Quantizer count drift {quantizer_actual}")
    return model


def reconstruction_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    trimmed = target[..., : prediction.shape[-1]]
    wave = F.l1_loss(prediction, trimmed)
    window = torch.hann_window(1024, device=prediction.device)
    pred_spec = torch.stft(prediction.squeeze(1), 1024, 256, window=window, return_complex=True).abs()
    true_spec = torch.stft(trimmed.squeeze(1), 1024, 256, window=window, return_complex=True).abs()
    return wave + F.l1_loss(torch.log(pred_spec.clamp(min=1e-5)), torch.log(true_spec.clamp(min=1e-5)))


STREAM_CACHE = receptive_field_samples()
MODEL_SAMPLE_RATE = SAMPLE_RATE


def stream_roundtrip(model: StreamCodec, waveform: torch.Tensor) -> torch.Tensor:
    """Encode and decode one hop at a time. Past audio is cached; future audio is not read."""
    frames = waveform.shape[-1] // HOP
    cache_samples = STREAM_CACHE
    cache = waveform.new_zeros(waveform.shape[0], 1, cache_samples)
    pieces = []
    for index in range(frames):
        chunk = waveform[..., index * HOP : (index + 1) * HOP]
        window = torch.cat([cache, chunk], dim=-1)
        codes = model.encode_frames(window)[..., -1:]
        if index == 0:
            audio = model.decode_frames(codes)
        else:
            # Re-decode the codes produced so far. The last hop is the new frame.
            previous = torch.cat(code_history, dim=-1)
            audio = model.decode_frames(torch.cat([previous, codes], dim=-1))[..., -HOP:]
        code_history = [codes] if index == 0 else code_history + [codes]
        pieces.append(audio[..., -HOP:])
        cache = window[..., -cache_samples:]
    return torch.cat(pieces, dim=-1)
