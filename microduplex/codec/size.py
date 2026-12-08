"""Causal 24 kHz / 12.5 Hz codec used by MD-003.

The network is convolutional and causal. Parameter totals below are computed
from the same layer list the PyTorch modules build, so a width cannot drift
from its reported size.
"""

from __future__ import annotations

HOP = 1920
SAMPLE_RATE = 24000
FRAME_RATE = 12.5
STRIDES = (4, 5, 6, 8, 2)
LATENT = 128
CODEBOOKS = 4
CODEBOOK_SIZE = 1024
QUANTIZER_PARAM_CAP = 2_000_000

# Non-codec int8 bytes that must still fit in the complete student.
# These remain the MD-002 caps. They are not built in MD-003.
REST_OF_STUDENT_BYTES = {
    "quantizer_tables": 2_000_000,
    "temporal_transformer": 36_000_000,
    "depth_transformer": 6_000_000,
    "embeddings": 6_000_000,
    "output_heads": 6_000_000,
    "language_conditioning": 1_000_000,
    "reserve": 20_000_000,
}


def conv_params(in_channels: int, out_channels: int, kernel: int) -> int:
    return in_channels * out_channels * kernel + out_channels


def _schedule(width: int, depth: int) -> list[int]:
    channels = [width]
    for index in range(depth):
        channels.append(min(width * (2 ** (index + 1)), width * 8))
    return channels


def encoder_param_count(width: int) -> int:
    channels = _schedule(width, len(STRIDES))
    total = conv_params(1, channels[0], 7)
    for index, stride in enumerate(STRIDES):
        incoming = channels[index]
        outgoing = channels[index + 1]
        for _dilation in (1, 3):
            total += conv_params(incoming, incoming, 3)
            total += conv_params(incoming, incoming, 1)
        total += conv_params(incoming, outgoing, stride * 2)
    total += conv_params(channels[-1], LATENT, 3)
    return total


def decoder_param_count(width: int) -> int:
    channels = list(reversed(_schedule(width, len(STRIDES))))
    total = conv_params(LATENT, channels[0], 3)
    for index, stride in enumerate(reversed(STRIDES)):
        incoming = channels[index]
        outgoing = channels[index + 1] if index + 1 < len(channels) else width
        total += conv_params(incoming, outgoing, stride * 2)
        for _dilation in (1, 3):
            total += conv_params(outgoing, outgoing, 3)
            total += conv_params(outgoing, outgoing, 1)
    total += conv_params(width, 1, 7)
    return total


def quantizer_param_count() -> int:
    return CODEBOOKS * CODEBOOK_SIZE * LATENT


def largest_width_at_or_below(counter, cap: int) -> int:
    chosen = 1
    for width in range(8, 512):
        if counter(width) <= cap:
            chosen = width
        else:
            break
    if counter(chosen) > cap:
        raise RuntimeError(f"No width fits under {cap}")
    return chosen


VARIANTS = (
    {"id": "c1", "encoder_cap": 15_000_000, "decoder_cap": 15_000_000},
    {"id": "c2", "encoder_cap": 20_000_000, "decoder_cap": 20_000_000},
    {"id": "c3", "encoder_cap": 25_000_000, "decoder_cap": 25_000_000},
)


def variant_table() -> list[dict]:
    rows = []
    rest = sum(REST_OF_STUDENT_BYTES.values())
    for spec in VARIANTS:
        encoder_width = largest_width_at_or_below(encoder_param_count, spec["encoder_cap"])
        decoder_width = largest_width_at_or_below(decoder_param_count, spec["decoder_cap"])
        encoder_params = encoder_param_count(encoder_width)
        decoder_params = decoder_param_count(decoder_width)
        quantizer_params = quantizer_param_count()
        codec_params = encoder_params + decoder_params + quantizer_params
        # Caps, not the slightly smaller fitted widths. The quantizer slot in
        # REST is the 2M ceiling, which is above the built table.
        complete_int8_bytes = spec["encoder_cap"] + spec["decoder_cap"] + rest
        rows.append(
            {
                "id": spec["id"],
                "encoder_width": encoder_width,
                "decoder_width": decoder_width,
                "encoder_params": encoder_params,
                "decoder_params": decoder_params,
                "quantizer_params": quantizer_params,
                "encoder_cap": spec["encoder_cap"],
                "decoder_cap": spec["decoder_cap"],
                "codec_params": codec_params,
                "complete_model_int8_bytes": complete_int8_bytes,
                "under_package_limit": complete_int8_bytes < 200_000_000,
                "status": "experimental_size",
            }
        )
    return rows


def receptive_field_samples() -> int:
    """Input samples that can affect one encoder frame, including the frame itself."""
    field = 1
    jump = 1
    field = field + (7 - 1) * jump
    for stride in STRIDES:
        for dilation in (1, 3):
            field = field + (3 - 1) * dilation * jump
            field = field + (1 - 1) * jump
        field = field + (stride * 2 - 1) * jump
        jump *= stride
    field = field + (3 - 1) * jump
    return field
