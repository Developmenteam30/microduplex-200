"""EnCodec target contract. This module does not edit the frozen codec."""

from __future__ import annotations

import torch

FRAME_HZ = 75
HOP = 320
CODEBOOKS = 8
VOCAB = 1024
BITS_PER_CODEBOOK = 10


def validate_tokens(codes: torch.Tensor, *, samples: int | None = None) -> dict:
    issues = []
    if codes.ndim != 3 or codes.shape[-1] != CODEBOOKS:
        issues.append(f"shape:{tuple(codes.shape)}")
    if codes.numel() and (int(codes.min()) < 0 or int(codes.max()) >= VOCAB):
        issues.append("range")
    frames = int(codes.shape[1]) if codes.ndim == 3 else 0
    if samples is not None and frames != samples // HOP:
        issues.append("frame_alignment")
    return {
        "ok": not issues,
        "issues": issues,
        "layout": "[batch, time, 8]",
        "codebooks": CODEBOOKS,
        "vocab": VOCAB,
        "bits_per_codebook": BITS_PER_CODEBOOK,
        "frame_hz": FRAME_HZ,
        "tokens_per_second": FRAME_HZ * CODEBOOKS,
        "codec": "encodec_24khz_6kbps",
    }


def encode_synthetic(waveform: torch.Tensor) -> dict:
    """Encode a [1, 1, samples] tone with the frozen 24 kHz model. The checkpoint file is only read."""
    from microduplex.live_pipeline import load_frozen_codec

    if waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.shape[1] != 1:
        raise ValueError("waveform is [1, 1, samples]")
    model = load_frozen_codec()
    model.eval()
    with torch.no_grad():
        encoded = model.encode(waveform)
        codes = encoded[0][0]
        decoded = model.decode(encoded)
    tokens = codes[0].transpose(0, 1).unsqueeze(0).contiguous()
    report = validate_tokens(tokens, samples=int(waveform.shape[-1]))
    report["decoded_shape"] = list(decoded.shape)
    report["decoder_length_delta"] = int(decoded.shape[-1]) - int(waveform.shape[-1])
    report["checkpoint_modified"] = False
    return report
