"""Exchange-quantum measurements for the frozen codec and Candidate C.

sequence_forward renumbers every window from position 0. It is the fresh-prefix
reference only. After the cache slides, the reference is a replay of the retained
frames with their original position ids. This module does not train or edit weights.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from microduplex.md023_infer import InferenceState, depth_argmax_codes, temporal_frame
from microduplex.md023_tokens import FRAME_DEADLINE_MS, HOP, summarize
from microduplex.train_forward import sequence_forward

QUANTA = (1, 2, 4, 8, 16)
AUDIO_MS = {1: 13.333, 2: 26.667, 4: 53.333, 8: 106.667, 16: 213.333}


def number_summary(values: list[float]) -> dict:
    raw = summarize([float(value) for value in values])
    return {"n": raw["n"], "p50": raw["p50_ms"], "p95": raw["p95_ms"], "p99": raw["p99_ms"], "max": raw["max_ms"]}


def event_order(events: dict) -> dict:
    names = (
        "input_capture",
        "input_frame_ready",
        "encode_complete",
        "inference_complete",
        "decode_complete",
        "playback_ring_enqueue",
    )
    missing = [name for name in names if events.get(name) is None]
    if missing:
        return {"ok": False, "missing": missing}
    values = [float(events[name]) for name in names]
    return {"ok": all(values[index] <= values[index + 1] for index in range(len(values) - 1)), "missing": []}


def deterministic_audio(frames: int) -> np.ndarray:
    count = int(frames) * HOP
    times = np.arange(count, dtype=np.float32) / 24000.0
    return (0.05 * np.sin(2.0 * np.pi * 440.0 * times)).astype(np.float32)


def _language(frames: int, device) -> torch.Tensor:
    return torch.zeros(1, frames, dtype=torch.long, device=device)


def sliding_cache_report(model, max_context: int, total_frames: int, checkpoints: list[int] | None = None) -> dict:
    """Compare the live cache with an absolute-position replay. Restores max_context."""
    saved = int(model.max_context)
    chosen = checkpoints or [max_context, max_context + 1]
    chosen = [item for item in chosen if 1 <= item <= total_frames]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20261208 + int(max_context))
    user = torch.randint(0, 1024, (total_frames, 8), generator=generator)
    state = InferenceState(max_context)
    state.bind(len(model.temporal))
    model.set_max_context(max_context)
    users = []
    companions = []
    previous = torch.zeros(1, 8, dtype=torch.long)
    hidden = None
    rows = []
    try:
        with torch.inference_mode():
            for index in range(total_frames):
                frame = user[index].view(1, 8)
                users.append(frame.clone())
                companions.append(previous.clone())
                hidden = temporal_frame(model, frame, previous, 0, state)
                previous = depth_argmax_codes(model, hidden).detach()
                done = index + 1
                if done not in chosen:
                    continue
                start = max(0, done - max_context)
                replay = InferenceState(max_context)
                replay.bind(len(model.temporal))
                replay.frame_index = start
                replay_hidden = None
                for cursor in range(start, done):
                    replay_hidden = temporal_frame(model, users[cursor], companions[cursor], 0, replay)
                difference = (replay_hidden - hidden).abs()
                replay_codes = depth_argmax_codes(model, replay_hidden)
                stream_codes = depth_argmax_codes(model, hidden)
                window_user = torch.stack([users[cursor].view(8) for cursor in range(start, done)], dim=0).unsqueeze(0)
                window_companion = torch.stack([companions[cursor].view(8) for cursor in range(start, done)], dim=0).unsqueeze(0)
                teacher = torch.zeros_like(window_user)
                sequenced = sequence_forward(model, window_user, window_companion, _language(done - start, window_user.device), teacher)
                sequence_difference = (sequenced["hidden"][:, -1, :] - hidden).abs()
                rows.append(
                    {
                        "frames_processed": done,
                        "max_context": max_context,
                        "cache_frames": state.cache_frames(),
                        "newest_position": done - 1,
                        "oldest_retained_position": start,
                        "evicted": start > 0,
                        "replay_max_abs": float(difference.max()),
                        "replay_mean_abs": float(difference.mean()),
                        "replay_token_agreement": bool(torch.equal(replay_codes, stream_codes)),
                        "sequence_forward_max_abs": float(sequence_difference.max()),
                        "sequence_forward_mean_abs": float(sequence_difference.mean()),
                        "sequence_forward_positions": "0..window-1",
                        "cache_positions": f"{start}..{done - 1}",
                    }
                )
    finally:
        model.set_max_context(saved)
    replay_max = [row["replay_max_abs"] for row in rows]
    replay_mean = [row["replay_mean_abs"] for row in rows]
    return {
        "max_context": max_context,
        "total_frames": total_frames,
        "checkpoints": rows,
        "replay_max_abs": max(replay_max) if replay_max else None,
        "replay_mean_abs": float(sum(replay_mean) / len(replay_mean)) if replay_mean else None,
        "token_agreement": all(row["replay_token_agreement"] for row in rows) if rows else None,
        "sequence_forward_is_sliding_reference": False,
        "reason": "sequence_forward assigns positions 0..T-1. The cache keeps the original frame index and drops the oldest keys.",
        "reference": "fresh cache replay of the retained window with the original position ids",
    }


def codec_quantum(codec, quantum: int, repeats: int, warmup: int) -> dict:
    from microduplex.live_pipeline import StreamingDecoder, StreamingEncoder

    encoder = StreamingEncoder(codec)
    decoder = StreamingDecoder(codec)
    audio = deterministic_audio(quantum)
    prime_started = time.perf_counter()
    _primed, _prime_elapsed = encoder.push(np.zeros(2240, dtype=np.float32))
    prime_ms = (time.perf_counter() - prime_started) * 1000.0
    for _ in range(warmup):
        frames, _elapsed = encoder.push(audio)
        for frame in frames:
            decoder.decode_frame(frame)
    encode_ms = []
    decode_batch_ms = []
    first_decode_ms = []
    per_frame_decode = []
    emitted = []
    lengths = []
    for _ in range(repeats):
        frames, elapsed = encoder.push(audio)
        encode_ms.append(elapsed * 1000.0)
        emitted.append(len(frames))
        batch_started = time.perf_counter()
        first = None
        for frame in frames:
            started = time.perf_counter()
            wave = np.asarray(decoder.decode_frame(frame)).reshape(-1)
            done = time.perf_counter()
            per_frame_decode.append((done - started) * 1000.0)
            lengths.append(int(wave.size))
            if first is None:
                first = (done - batch_started) * 1000.0
        decode_batch_ms.append((time.perf_counter() - batch_started) * 1000.0)
        if first is not None:
            first_decode_ms.append(first)
    encode_seconds = sum(encode_ms) / 1000.0
    emitted_total = sum(emitted)
    decode_seconds = sum(decode_batch_ms) / 1000.0
    return {
        "quantum": quantum,
        "audio_ms": AUDIO_MS[quantum],
        "repeats": repeats,
        "warmup": warmup,
        "prime_ms_untimed": prime_ms,
        "encode_ms": number_summary(encode_ms),
        "decode_batch_ms": number_summary(decode_batch_ms),
        "decode_per_frame_ms": number_summary(per_frame_decode),
        "first_decoded_frame_ms": number_summary(first_decode_ms),
        "frames_emitted_per_repeat": emitted,
        "encode_frames_per_second": None if encode_seconds <= 0 else emitted_total / encode_seconds,
        "decode_frames_per_second": None if decode_seconds <= 0 else len(per_frame_decode) / decode_seconds,
        "amortized_encode_ms": None if emitted_total == 0 else sum(encode_ms) / emitted_total,
        "decoded_lengths": sorted(set(lengths)),
        "codec_lock_wait_ms": {"n": repeats, "p50": 0.0, "note": "Offline bench runs encode and decode on one thread, so nothing else waits for the lock."},
        "codec_lock_hold_ms": number_summary([encode + decode for encode, decode in zip(encode_ms, decode_batch_ms)]),
    }


def model_quantum(model, quantum: int, repeats: int, warmup: int, max_context: int = 150) -> dict:
    from microduplex.md023_infer import BlockCacheStep

    saved = int(model.max_context)
    step = BlockCacheStep(model, max_context, 0)
    frame = torch.zeros(8, dtype=torch.long)
    try:
        for _ in range(warmup):
            step.step(frame)
        totals = []
        firsts = []
        amortized = []
        misses = 0
        samples = 0
        batch_budget_misses = 0
        for _ in range(repeats):
            started = time.perf_counter()
            first = None
            for _frame in range(quantum):
                result = step.step(frame)
                samples += 1
                if result["deadline_miss"]:
                    misses += 1
                if first is None:
                    first = result["seconds"] * 1000.0
            total = (time.perf_counter() - started) * 1000.0
            totals.append(total)
            firsts.append(first)
            amortized.append(total / quantum)
            if total > quantum * FRAME_DEADLINE_MS:
                batch_budget_misses += 1
        cache_frames = step.state.cache_frames()
    finally:
        model.set_max_context(saved)
    return {
        "quantum": quantum,
        "max_context": max_context,
        "repeats": repeats,
        "warmup_steps": warmup,
        "batch_ms": number_summary(totals),
        "first_frame_ms": number_summary(firsts),
        "amortized_ms": number_summary(amortized),
        "per_frame_deadline_ms": FRAME_DEADLINE_MS,
        "per_frame_deadline_misses": misses,
        "per_frame_samples": samples,
        "batch_budget_ms": quantum * FRAME_DEADLINE_MS,
        "batch_budget_misses": batch_budget_misses,
        "batch_budget_samples": repeats,
        "cache_frames": cache_frames,
        "inference_frames_per_second": None if sum(totals) <= 0 else (repeats * quantum) / (sum(totals) / 1000.0),
        "single_frame_deadline_applies_to_batch_total": False,
    }
