"""Tail comparison against a second, unmodified EnCodec instance.

The streaming adapter module is not edited. Zero-fill is an experiment in this file.
"""

from __future__ import annotations

import numpy as np
import torch

from microduplex.encodec_stream import EncodecStreamSession, priming_samples
from microduplex.live_pipeline import HOP, StreamingDecoder, load_frozen_codec


def _tone(n: int, frequency: float = 180.0) -> np.ndarray:
    times = np.arange(n, dtype=np.float64) / 24000.0
    return (0.05 * np.sin(2.0 * np.pi * frequency * times)).astype(np.float32)


def _official(model, samples: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(np.ascontiguousarray(samples)).view(1, 1, -1)
    with torch.inference_mode():
        decoded = model.decode(model.encode(tensor))
    return decoded[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)


def _stream(model, samples: np.ndarray) -> tuple[np.ndarray, int, int]:
    session = EncodecStreamSession(model)
    pieces = []
    audio = session.push(samples)
    if audio.size:
        pieces.append(audio)
    flushed = session.flush()
    if flushed.size:
        pieces.append(flushed)
    emitted = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    return emitted, int(session.pending.size), int(session.input_samples)


def _error(left: np.ndarray, right: np.ndarray) -> dict:
    n = min(left.size, right.size)
    if n == 0:
        return {"compared": 0, "max_abs": None, "rms": None}
    delta = left[:n].astype(np.float64) - right[:n].astype(np.float64)
    return {"compared": int(n), "max_abs": float(np.max(np.abs(delta))), "rms": float(np.sqrt(np.mean(delta * delta)))}


def investigate(lengths: tuple[int, ...] = (2240, 2560, 2561, 5000, 2240 + 100)) -> dict:
    official_model = load_frozen_codec()
    stream_model = load_frozen_codec()
    prime = priming_samples(stream_model)
    rows = []
    for length in lengths:
        samples = _tone(length)
        official = _official(official_model, samples)
        streamed, pending, seen = _stream(stream_model, samples)
        expected_pending = length if length < prime else (length - prime) % HOP
        rows.append(
            {
                "samples": length,
                "official_length": int(official.size),
                "stream_length": int(streamed.size),
                "pending": pending,
                "expected_pending_after_prime": expected_pending if length >= prime else length,
                "prefix": _error(streamed, official),
                "length_matches_official": int(streamed.size) == int(official.size),
                "input_samples": seen,
                "pending_matches_remainder": pending == expected_pending,
            }
        )
    padded = _zero_pad_probe(stream_model, official_model)
    return {
        "adapter_modified": False,
        "priming_samples": prime,
        "hop": HOP,
        "rows": rows,
        "zero_pad_probe": padded,
        "proposal": (
            "Emitted streaming audio is the primed offline prefix only when the lengths match in the table. "
            "A remainder below one hop stays pending. Filling that remainder with zeros is a different waveform, "
            "so it is not the official tail. A verified finalization would encode the original remainder with real "
            "samples, which this adapter cannot see until they arrive."
        ),
    }


def _zero_pad_probe(stream_model, official_model) -> dict:
    body = _tone(2240 + 100)
    official = _official(official_model, body)
    session = EncodecStreamSession(stream_model)
    first = session.push(body)
    pending = int(session.pending.size)
    pad = HOP - pending
    second = session.push(np.zeros(pad, dtype=np.float32))
    streamed = np.concatenate([part for part in (first, second) if part.size])
    return {
        "body_samples": int(body.size),
        "zeros_appended": int(pad),
        "official_length": int(official.size),
        "padded_stream_length": int(streamed.size),
        "against_official_body": _error(streamed, official),
        "equivalent": False,
    }


def decoder_accepts_eight(model=None) -> dict:
    codec = model or load_frozen_codec()
    decoder = StreamingDecoder(codec)
    codes = torch.zeros(1, 8, dtype=torch.long)
    audio = decoder.decode_frame(codes)
    session = EncodecStreamSession(codec)
    return {"code_shape": list(codes.shape), "audio_samples": int(audio.size), "session_hop": int(session.hop)}
