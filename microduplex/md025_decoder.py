"""Decoder timing and scheduling checks for the frozen EnCodec checkpoint.

The streaming adapter and the checkpoint stay unchanged. A second module
shell may share the same parameter storage so two threads can run without
a second copy of the neural package.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import torch

from microduplex.encodec_stream import _SESSION
from microduplex.live_pipeline import StreamingDecoder, StreamingEncoder, load_frozen_codec
from microduplex.md023_tokens import HOP
from microduplex.md024_quantum import deterministic_audio, number_summary

SCHEDULES = (
    "shared_lock",
    "separate_locks",
    "independent_decoder",
    "decoder_priority",
    "bounded_concurrent",
)


def tied_decoder_shell(source):
    """A second EnCodec module whose parameters use the source storage.

    The checkpoint file is not copied. The shell exists so encode and decode
    do not enter the same module object at the same time.
    """
    shell = load_frozen_codec()
    source_params = dict(source.named_parameters())
    for name, param in shell.named_parameters():
        param.data = source_params[name].data
    source_buffers = dict(source.named_buffers())
    for name, buf in shell.named_buffers():
        other = source_buffers.get(name)
        if other is not None and other.shape == buf.shape:
            buf.data = other.data
    shell.eval()
    return shell


def weights_are_shared(source, shell) -> bool:
    left = dict(source.named_parameters())
    for name, param in shell.named_parameters():
        if param.data.data_ptr() != left[name].data.data_ptr():
            return False
    return True


def profile_decode_frame(decoder: StreamingDecoder, codes: torch.Tensor) -> dict:
    """Time the same steps StreamingDecoder.decode_frame performs, one frame."""
    started = time.perf_counter()
    frame = codes.detach().to(dtype=torch.long).view(1, 8, 1)
    converted = time.perf_counter()
    token = _SESSION.set(decoder.session)
    bound = time.perf_counter()
    try:
        with torch.inference_mode():
            wave = decoder.model.decode([(frame, None)])
        neural_done = time.perf_counter()
    finally:
        _SESSION.reset(token)
    audio = wave[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)
    copied = time.perf_counter()
    return {
        "samples": int(audio.size),
        "tensor_conversion_ms": (converted - started) * 1000.0,
        "state_bind_ms": (bound - converted) * 1000.0,
        "neural_decode_ms": (neural_done - bound) * 1000.0,
        "output_conversion_ms": (copied - neural_done) * 1000.0,
        "lock_wait_ms": 0.0,
        "buffer_copy_ms": (copied - neural_done) * 1000.0,
    }


def decode_many(decoder: StreamingDecoder, frames: list[torch.Tensor]) -> np.ndarray:
    """One decoder call for several code frames. Does not change the adapter."""
    stacked = torch.stack([frame.detach().to(dtype=torch.long).view(8) for frame in frames], dim=1)
    token = _SESSION.set(decoder.session)
    try:
        with torch.inference_mode():
            wave = decoder.model.decode([(stacked.view(1, 8, -1), None)])
    finally:
        _SESSION.reset(token)
    return wave[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)


def _fresh_decoder(model) -> StreamingDecoder:
    return StreamingDecoder(model)


def sequential_reference(model, frames: list[torch.Tensor]) -> np.ndarray:
    decoder = _fresh_decoder(model)
    pieces = [np.asarray(decoder.decode_frame(frame), dtype=np.float32).reshape(-1) for frame in frames]
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


def batch_equivalence(model, count: int) -> dict:
    codes = [torch.randint(0, 1024, (8,), dtype=torch.long) for _ in range(count)]
    sequential = sequential_reference(model, codes)
    batched = decode_many(_fresh_decoder(model), codes)
    limit = min(sequential.size, batched.size)
    if limit == 0:
        diff = None
    else:
        diff = float(np.max(np.abs(sequential[:limit] - batched[:limit])))
    return {
        "frames": count,
        "sequential_samples": int(sequential.size),
        "batched_samples": int(batched.size),
        "max_abs": diff,
        "equivalent": diff is not None and diff < 1e-4 and sequential.size == batched.size,
        "hop_samples": HOP,
        "batched_hops_exact": batched.size == count * HOP,
    }


def stage_profile(model, frames: int = 24) -> dict:
    decoder = _fresh_decoder(model)
    rows = [profile_decode_frame(decoder, torch.randint(0, 1024, (8,), dtype=torch.long)) for _ in range(frames)]
    keys = (
        "tensor_conversion_ms",
        "state_bind_ms",
        "neural_decode_ms",
        "output_conversion_ms",
        "lock_wait_ms",
        "buffer_copy_ms",
    )
    summary = {key: number_summary([row[key] for row in rows]) for key in keys}
    neural = summary["neural_decode_ms"]["p50"] or 0.0
    total = sum((summary[key]["p50"] or 0.0) for key in keys if key != "buffer_copy_ms")
    dominant = max(keys, key=lambda key: summary[key]["p50"] or 0.0)
    return {
        "frames": frames,
        "stages_ms": summary,
        "samples_per_frame": sorted({row["samples"] for row in rows}),
        "dominant_stage": dominant,
        "neural_share_of_p50": None if total <= 0 else neural / total,
        "isolated_lock_wait_ms": 0.0,
        "note": "Isolated decode has no second thread, so lock wait is zero. Buffer copy is the numpy view of the decoder tensor.",
    }


def _overlap(encode_fn, decode_fn) -> tuple[bool, str | None]:
    errors: list[str] = []

    def run(fn) -> None:
        try:
            fn()
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

    left = threading.Thread(target=run, args=(encode_fn,))
    right = threading.Thread(target=run, args=(decode_fn,))
    left.start()
    right.start()
    left.join()
    right.join()
    if errors:
        return False, "; ".join(errors)
    return True, None


def probe_same_module_concurrency(model, frames: int = 16) -> dict:
    """Ask whether one module object can encode and decode at the same time."""
    audio = deterministic_audio(frames + 8)
    reference_encoder = StreamingEncoder(model)
    reference_encoder.push(np.zeros(2240, dtype=np.float32))
    codes, _elapsed = reference_encoder.push(audio[: frames * HOP])
    reference_audio = sequential_reference(model, codes)
    live_encoder = StreamingEncoder(model)
    live_decoder = StreamingDecoder(model)
    encoded: list = []
    decoded: list = []

    def encode() -> None:
        live_encoder.push(np.zeros(2240, dtype=np.float32))
        produced, _elapsed = live_encoder.push(audio[: frames * HOP])
        encoded.extend(produced)

    def decode() -> None:
        for frame in codes:
            decoded.append(np.asarray(live_decoder.decode_frame(frame), dtype=np.float32).reshape(-1))

    ok, error = _overlap(encode, decode)
    got = np.concatenate(decoded) if decoded else np.zeros(0, dtype=np.float32)
    limit = min(got.size, reference_audio.size)
    diff = None if limit == 0 else float(np.max(np.abs(got[:limit] - reference_audio[:limit])))
    safe = bool(ok and diff is not None and diff < 1e-3 and got.size == reference_audio.size and len(encoded) == len(codes))
    return {
        "safe": safe,
        "completed": ok,
        "error": error,
        "max_abs": diff,
        "encoded_frames": len(encoded),
        "reference_frames": len(codes),
        "reason": "One nn.Module is shared. Separate locks are safe only when this overlap matches the serial decoder.",
    }


def probe_independent_shell(model, frames: int = 16) -> dict:
    shell = tied_decoder_shell(model)
    shared = weights_are_shared(model, shell)
    audio = deterministic_audio(frames + 8)
    reference_encoder = StreamingEncoder(model)
    reference_encoder.push(np.zeros(2240, dtype=np.float32))
    codes, _elapsed = reference_encoder.push(audio[: frames * HOP])
    reference_audio = sequential_reference(shell, codes)
    live_encoder = StreamingEncoder(model)
    live_decoder = StreamingDecoder(shell)
    encoded: list = []
    decoded: list = []

    def encode() -> None:
        live_encoder.push(np.zeros(2240, dtype=np.float32))
        produced, _elapsed = live_encoder.push(audio[: frames * HOP])
        encoded.extend(produced)

    def decode() -> None:
        for frame in codes:
            decoded.append(np.asarray(live_decoder.decode_frame(frame), dtype=np.float32).reshape(-1))

    ok, error = _overlap(encode, decode)
    got = np.concatenate(decoded) if decoded else np.zeros(0, dtype=np.float32)
    limit = min(got.size, reference_audio.size)
    diff = None if limit == 0 else float(np.max(np.abs(got[:limit] - reference_audio[:limit])))
    fingerprint_before = source_fingerprint(model)
    _ = live_decoder.decode_frame(codes[0]) if codes else None
    fingerprint_after = source_fingerprint(model)
    return {
        "weights_shared": shared,
        "package_duplicated": False,
        "safe": bool(ok and shared and diff is not None and diff < 1e-3 and got.size == reference_audio.size),
        "completed": ok,
        "error": error,
        "max_abs": diff,
        "weights_unchanged": fingerprint_before == fingerprint_after,
        "checkpoint_file_copied": False,
    }


def source_fingerprint(model) -> str:
    import hashlib

    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def batch_timing(model, quantum: int, repeats: int = 6) -> dict:
    codes = [torch.randint(0, 1024, (8,), dtype=torch.long) for _ in range(quantum)]
    equivalence = batch_equivalence(model, quantum)
    sequential_ms = []
    batch_ms = []
    first_ms = []
    for _ in range(repeats):
        decoder = _fresh_decoder(model)
        started = time.perf_counter()
        first = None
        for frame in codes:
            piece_started = time.perf_counter()
            decoder.decode_frame(frame)
            if first is None:
                first = (time.perf_counter() - piece_started) * 1000.0
        sequential_ms.append((time.perf_counter() - started) * 1000.0)
        first_ms.append(first)
        batch_decoder = _fresh_decoder(model)
        batch_started = time.perf_counter()
        decode_many(batch_decoder, codes)
        batch_ms.append((time.perf_counter() - batch_started) * 1000.0)
    seq_seconds = sum(sequential_ms) / 1000.0
    batch_seconds = sum(batch_ms) / 1000.0
    return {
        "quantum": quantum,
        "repeats": repeats,
        "equivalence": equivalence,
        "sequential_batch_ms": number_summary(sequential_ms),
        "single_call_batch_ms": number_summary(batch_ms),
        "sequential_first_frame_ms": number_summary(first_ms),
        "single_call_first_frame_ms": number_summary(batch_ms),
        "sequential_frames_per_second": None if seq_seconds <= 0 else (repeats * quantum) / seq_seconds,
        "single_call_frames_per_second": None if batch_seconds <= 0 else (repeats * quantum) / batch_seconds,
        "amortized_sequential_ms": None if quantum == 0 else sum(sequential_ms) / (repeats * quantum),
        "amortized_single_call_ms": None if quantum == 0 else sum(batch_ms) / (repeats * quantum),
        "single_call_used_in_pipeline": False,
        "reason": "A single call returns the whole chunk at once, so its first frame is not available earlier than the batch. It is used only when it matches sequential decode_frame.",
    }
