"""MD-004D measurements. Does not train and does not edit the streaming adapter."""

from __future__ import annotations

import csv
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from encodec.model import EncodecModel
from microduplex.c3_guard import file_sha256
from microduplex.encodec_stream import EncodecStreamSession, priming_samples
from microduplex.fleurs_train import precheck
from scripts.benchmark_md004 import (
    MAX_SAMPLES,
    MIN_SAMPLES,
    SAMPLE_RATE,
    _correlation,
    _hashes,
    _protection_issues,
    _read,
    _rms,
    _write_wav,
)

ADAPTER = ROOT / "microduplex" / "encodec_stream.py"
CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
PACKAGE_LIMIT = 200_000_000
SEED = 20261204
LISTENING = ROOT / "reports" / "md004d" / "listening"
SITE = ROOT / ".venv" / "lib" / "python3.12" / "site-packages"


def main() -> int:
    adapter_before = file_sha256(ADAPTER)
    before = _hashes()
    if _protection_issues(before):
        print(json.dumps({"refusing": _protection_issues(before)}))
        return 2
    checked = precheck(ROOT)
    if not checked["ok"]:
        print(json.dumps({"precheck_failed": checked["issues"]}))
        return 2
    clips = _clips(checked)
    print(f"validation clips {len(clips)}", flush=True)
    model = EncodecModel.encodec_model_24khz()
    model.set_target_bandwidth(6.0)
    model.eval()
    hop = int(model.encoder.hop_length)
    prime = priming_samples(model)
    source = clips[0]["audio"]
    finalization = _finalization(model, source, hop, prime)
    print("finalization done", flush=True)
    stability = _stability(model, source, hop, prime)
    print("stability done", flush=True)
    listening_rows, score_rows = _listening(model, clips)
    package = _package(model)
    adapter_after = file_sha256(ADAPTER)
    if adapter_after != adapter_before or _hashes() != before:
        print(json.dumps({"refusing": "a protected file changed"}))
        return 2
    common = {
        "adapter_sha256_before": adapter_before,
        "adapter_sha256_after": adapter_after,
        "adapter_modified": False,
        "checkpoint_bytes": CHECKPOINT.stat().st_size,
        "training_performed": False,
        "test_split_used": False,
        "hashes_unchanged": True,
        "hashes": before,
        "hop_samples": hop,
        "priming_samples": prime,
        "priming_ms": prime / SAMPLE_RATE * 1000.0,
    }
    _write(ROOT / "reports" / "md004d_finalization_metrics.json", {**common, **finalization})
    _write(ROOT / "reports" / "md004d_stability_metrics.json", {**common, **stability})
    _write(ROOT / "reports" / "md004d_package_metrics.json", {**common, **package})
    _csv(ROOT / "reports" / "md004d_listening_manifest.csv", listening_rows)
    _csv(ROOT / "reports" / "md004d_listening_scores.csv", score_rows)
    print(json.dumps({"wrote": "md004d", "listeners": 0, "adapter_modified": False}))
    return 0


def _finalization(model, audio: np.ndarray, hop: int, prime: int) -> dict:
    lengths = [1, 2, 16, 100, 319, 320, 321, 640, 1000, 1919, 1920, 2239, 2240, 2241, 5000]
    for multiple in (1, 2, 7, 8, 15, 16, 100):
        for delta in (-1, 0, 1):
            lengths.append(multiple * hop + delta)
    rng = np.random.default_rng(SEED)
    lengths.extend(int(value) for value in rng.integers(1, 48001, size=16))
    lengths = sorted(set(length for length in lengths if length > 0))
    rows = [_one_length(model, audio, length, hop, prime) for length in lengths]
    zero_pad = _zero_pad_trial(model, audio, hop, prime)
    repeat = _repeat_trial(model, audio, (320, 321, 2240, 2241, 5000, 12345))
    contract_holds = all(row["session_accounts_for_every_input_sample"] and row["repeated_run_max_abs"] == 0.0 for row in rows)
    official_length_holds = all(row["official_length"] == row["input_samples"] for row in rows)
    stream_matches_official_length = all(row["stream_length"] == row["official_length"] for row in rows)
    return {
        "official_length_contract": "EncodecModel.forward trims the decode to the input length.",
        "streaming_length_contract": "Nothing is emitted before 2240 samples. flush then emits only whole 320-sample hops and leaves the remainder pending.",
        "official_length_holds": official_length_holds,
        "streaming_matches_official_length": stream_matches_official_length,
        "session_accounts_for_inputs": contract_holds,
        "cases": rows,
        "zero_pad_finalize_trial": zero_pad,
        "repeated_runs": repeat,
        "architectural_limitation": {
            "exact_final_fragment_from_streaming_state": False,
            "reason": "The official tail uses each convolution's right pad computed from the full length. flush does not apply that pad. Pushing zeros through the next hop does not reproduce it.",
        },
    }


def _one_length(model, audio: np.ndarray, length: int, hop: int, prime: int) -> dict:
    clip = _material(audio, length)
    official = _offline(model, clip)
    first, pending_first, flush_first = _stream(model, clip)
    second, pending_second, flush_second = _stream(model, clip)
    limit = min(first.shape[0], official.shape[0])
    difference = first[:limit].astype(np.float64) - official[:limit].astype(np.float64) if limit else np.zeros(0)
    expected_stream = 0 if length < prime else (length // hop) * hop
    expected_pending = length if length < prime else length % hop
    return {
        "input_samples": length,
        "official_length": int(official.shape[0]),
        "stream_length": int(first.shape[0]),
        "flush_returned_samples": int(flush_first.shape[0]),
        "pending_samples": pending_first,
        "expected_stream_length": expected_stream,
        "expected_pending_samples": expected_pending,
        "matches_streaming_contract": bool(first.shape[0] == expected_stream and pending_first == expected_pending and flush_first.shape[0] == 0),
        "session_accounts_for_every_input_sample": bool(first.shape[0] + pending_first == length),
        "samples_absent_from_output": int(length - first.shape[0]),
        "duplicate_samples": bool(first.shape[0] > official.shape[0]),
        "overlap_correlation": _correlation(official[:limit], first[:limit]) if limit else None,
        "overlap_max_abs": float(np.max(np.abs(difference))) if difference.size else None,
        "repeated_run_max_abs": _pair_max_abs(first, second),
        "repeated_pending_match": bool(pending_first == pending_second and flush_first.shape[0] == flush_second.shape[0]),
    }


def _zero_pad_trial(model, audio: np.ndarray, hop: int, prime: int) -> dict:
    clip = _material(audio, 5000)
    official = _offline(model, clip)
    session = EncodecStreamSession(model)
    streamed = session.push(clip)
    pending = int(session.pending.size)
    pad = hop - (pending % hop) if pending % hop else 0
    extra = session.push(np.zeros(pad, dtype=np.float32)) if pad else np.zeros(0, dtype=np.float32)
    tail = extra[:pending] if pending else extra
    reference = official[streamed.shape[0] : streamed.shape[0] + tail.shape[0]]
    limit = min(tail.shape[0], reference.shape[0])
    return {
        "input_samples": 5000,
        "pending_before_zeros": pending,
        "zeros_pushed": pad,
        "tail_max_abs_vs_official": float(np.max(np.abs(tail[:limit] - reference[:limit]))) if limit else None,
        "matches_official_tail": bool(limit and float(np.max(np.abs(tail[:limit] - reference[:limit]))) < 1e-4),
    }


def _repeat_trial(model, audio: np.ndarray, lengths: tuple[int, ...]) -> list[dict]:
    rows = []
    for length in lengths:
        clip = _material(audio, length)
        runs = [_stream(model, clip)[0] for _ in range(3)]
        rows.append({
            "input_samples": length,
            "max_abs_across_runs": max(_pair_max_abs(runs[0], other) for other in runs[1:]),
            "lengths": [int(run.shape[0]) for run in runs],
        })
    return rows


def _stability(model, audio: np.ndarray, hop: int, prime: int) -> dict:
    sessions = {
        "five_minutes_speech": _long_session(model, audio, seconds=300, speech_seconds=300, label="continuous_speech"),
        "fifteen_minutes_speech_then_silence": _long_session(model, audio, seconds=900, speech_seconds=450, label="speech_then_silence"),
        "thirty_minutes_speech_silence_speech": _long_session(model, audio, seconds=1800, speech_seconds=600, silence_seconds=600, label="speech_silence_speech"),
    }
    sessions["resets"] = _resets(model, audio)
    sessions["abandoned"] = _abandoned(model, audio)
    sessions["interleaved"] = _interleaved(model, audio)
    sessions["long_then_partial"] = _long_then_partial(model, audio, hop, prime)
    return {"sessions": sessions, "memory_stabilized": _stabilized(sessions)}


def _long_session(model, audio: np.ndarray, seconds: int, speech_seconds: int, label: str, silence_seconds: int | None = None) -> dict:
    total = seconds * SAMPLE_RATE
    speech = speech_seconds * SAMPLE_RATE
    chunk = 1920
    session = EncodecStreamSession(model)
    emitted = 0
    nonfinite = 0
    kept = np.zeros(0, dtype=np.float32)
    keep = 10 * SAMPLE_RATE
    rss = []
    next_mark = 0
    cursor = 0
    started = time.perf_counter()
    while cursor < total:
        count = min(chunk, total - cursor)
        block = _block(audio, cursor, count, speech, silence_seconds)
        output = session.push(block)
        cursor += count
        if output.size:
            nonfinite += int(np.size(output) - np.isfinite(output).sum())
            emitted += int(output.shape[0])
            if kept.shape[0] < keep:
                room = keep - kept.shape[0]
                kept = np.concatenate((kept, output[:room]))
        if cursor >= next_mark:
            rss.append({"audio_seconds": cursor / SAMPLE_RATE, "rss_bytes": _current_rss(), "pending_samples": int(session.pending.size), "emitted_samples": emitted})
            next_mark += 30 * SAMPLE_RATE
            print(f"{label} {cursor / SAMPLE_RATE:.0f}s", flush=True)
    tail = session.flush()
    if tail.size:
        nonfinite += int(np.size(tail) - np.isfinite(tail).sum())
        emitted += int(tail.shape[0])
    prefix = _block(audio, 0, kept.shape[0], speech, silence_seconds)
    offline = _offline(model, prefix) if kept.size else np.zeros(0, dtype=np.float32)
    limit = min(kept.shape[0], offline.shape[0])
    rss.append({"audio_seconds": seconds, "rss_bytes": _current_rss(), "pending_samples": int(session.pending.size), "emitted_samples": emitted})
    growth = int(rss[-1]["rss_bytes"] - rss[0]["rss_bytes"]) if len(rss) >= 2 else 0
    return {
        "label": label,
        "requested_seconds": seconds,
        "wall_seconds": time.perf_counter() - started,
        "input_samples": total,
        "output_samples": emitted,
        "output_length_matches_input": bool(emitted == total),
        "pending_samples": int(session.pending.size),
        "nonfinite_samples": nonfinite,
        "prefix_seconds_compared": limit / SAMPLE_RATE,
        "prefix_correlation_vs_offline": _correlation(offline[:limit], kept[:limit]) if limit else None,
        "rss_samples": rss,
        "rss_growth_bytes": growth,
        "peak_rss_bytes": max(point["rss_bytes"] for point in rss),
    }


def _resets(model, audio: np.ndarray) -> dict:
    official = _offline(model, audio)
    session = EncodecStreamSession(model)
    correlations = []
    pending = None
    for _ in range(20):
        session.push(audio[:3000])
        session.reset()
        pieces = [session.push(audio[start : start + 960]) for start in range(0, audio.shape[0], 960)]
        flushed = session.flush()
        pieces.append(flushed)
        streamed = np.concatenate([piece for piece in pieces if piece.size])
        pending = int(session.pending.size)
        limit = min(streamed.shape[0], official.shape[0])
        correlations.append(_correlation(official[:limit], streamed[:limit]))
    return {
        "resets": 20,
        "min_correlation": min(correlations) if correlations else None,
        "pending_after_last": pending,
        "length_match": bool(streamed.shape[0] == audio.shape[0]),
    }


def _abandoned(model, audio: np.ndarray) -> dict:
    left = EncodecStreamSession(model)
    left.push(audio[: SAMPLE_RATE])
    del left
    streamed, pending, _flush = _stream(model, audio)
    official = _offline(model, audio)
    limit = min(streamed.shape[0], official.shape[0])
    return {
        "correlation": _correlation(official[:limit], streamed[:limit]),
        "pending_samples": pending,
        "length_match": bool(streamed.shape[0] == audio.shape[0]),
    }


def _interleaved(model, audio: np.ndarray) -> dict:
    other = np.random.default_rng(SEED).standard_normal(audio.shape[0]).astype(np.float32) * 0.05
    official = _offline(model, audio)
    left = EncodecStreamSession(model)
    right = EncodecStreamSession(model)
    head = left.push(audio[:2240])
    right.push(other[:2240])
    rest_parts = []
    for start in range(2240, audio.shape[0], 960):
        rest_parts.append(left.push(audio[start : start + 960]))
        right.push(other[start : start + 960])
    rest_parts.append(left.flush())
    streamed = np.concatenate([head, *[part for part in rest_parts if part.size]])
    limit = min(official.shape[0], streamed.shape[0])
    return {
        "correlation": _correlation(official[:limit], streamed[:limit]),
        "max_abs": float(np.max(np.abs(streamed[:limit] - official[:limit]))),
        "pending_samples": int(left.pending.size),
    }


def _long_then_partial(model, audio: np.ndarray, hop: int, prime: int) -> dict:
    session = EncodecStreamSession(model)
    total = 60 * SAMPLE_RATE
    cursor = 0
    emitted = 0
    while cursor < total:
        count = min(1920, total - cursor)
        output = session.push(_block(audio, cursor, count, total, None))
        cursor += count
        emitted += int(output.shape[0])
    extra = _block(audio, total, 200, total + 200, None)
    more = session.push(extra)
    flushed = session.flush()
    emitted += int(more.shape[0]) + int(flushed.shape[0])
    return {
        "input_samples": total + 200,
        "output_samples": emitted,
        "pending_samples": int(session.pending.size),
        "flush_returned_samples": int(flushed.shape[0]),
        "tail_emitted": bool(emitted == total + 200),
        "samples_absent_from_output": int(total + 200 - emitted),
    }


def _listening(model, clips) -> tuple[list[dict], list[dict]]:
    LISTENING.mkdir(parents=True, exist_ok=True)
    choices = []
    for language in ("hindi", "english"):
        pool = [clip for clip in clips if clip["language"] == language]
        for condition, selected in _conditions(pool).items():
            for clip in selected:
                choices.append((language, condition, clip))
    order = list(enumerate(choices))
    random.Random(SEED).shuffle(order)
    manifest = []
    scores = []
    for slot, (language, condition, clip) in order:
        blind_id = f"D{slot + 1:03d}"
        reconstruction, _pending, _flush = _stream(model, clip["audio"], 1920)
        source_audio = clip["audio"][: reconstruction.shape[0]]
        restored = reconstruction[: source_audio.shape[0]]
        swap = random.Random(SEED + slot).randrange(2) == 1
        left_role, right_role = ("reconstruction", "source") if swap else ("source", "reconstruction")
        left_audio, right_audio = (restored, source_audio) if swap else (source_audio, restored)
        left = LISTENING / f"{blind_id}-x.wav"
        right = LISTENING / f"{blind_id}-y.wav"
        _write_wav(left, left_audio)
        _write_wav(right, right_audio)
        for role, path, samples in ((left_role, left, left_audio), (right_role, right, right_audio)):
            manifest.append({
                "sample_id": f"{blind_id}-{role}",
                "blind_id": blind_id,
                "language": language,
                "condition": condition,
                "role": role,
                "path": str(path.relative_to(ROOT)),
                "sha256": _sha_audio(samples),
                "source_sha256": clip["sha256"],
            })
        scores.append({
            "blind_id": blind_id,
            "listener_id": "",
            "listener_language": "",
            "intelligibility": "",
            "naturalness": "",
            "distortion": "",
            "missing_or_altered": "",
            "overall_preference": "",
        })
    return manifest, scores


def _package(model) -> dict:
    def nbytes(tensors) -> int:
        return int(sum(tensor.numel() * tensor.element_size() for tensor in tensors))

    state = model.state_dict()
    checkpoint = CHECKPOINT.stat().st_size
    neural = {
        "checkpoint_file_bytes": checkpoint,
        "state_dict_bytes": nbytes(state.values()),
        "encoder_parameter_bytes": nbytes(model.encoder.parameters()),
        "decoder_parameter_bytes": nbytes(model.decoder.parameters()),
        "quantizer_parameter_bytes": nbytes(model.quantizer.parameters()),
        "quantizer_buffer_bytes": nbytes(model.quantizer.buffers()),
    }
    runtime = {}
    for name in ("torch", "numpy", "encodec", "torchaudio"):
        path = SITE / name
        runtime[name] = _du(path) if path.exists() else None
    runtime_total = sum(value for value in runtime.values() if value)
    return {
        "neural_assets": neural,
        "neural_package_bytes": checkpoint,
        "neural_package_limit_bytes": PACKAGE_LIMIT,
        "remaining_dialogue_budget_bytes": PACKAGE_LIMIT - checkpoint,
        "package_within_200mb": checkpoint < PACKAGE_LIMIT,
        "runtime_directories_bytes": runtime,
        "runtime_directories_total_bytes": runtime_total,
        "application_download_bytes": None,
        "application_download_note": "Desktop site-package sizes are not a phone application download. The checkpoint is the neural asset only.",
        "installed_license": "CC BY-NC 4.0, read from encodec 0.1.1 dist-info and the v0.1.1 git tag",
        "upstream_main_license": "MIT, read from facebookresearch/encodec main",
        "commercial_use_cleared": False,
    }


def _stream(model, audio: np.ndarray, chunk: int = 960):
    session = EncodecStreamSession(model)
    pieces = [session.push(audio[start : start + chunk]) for start in range(0, audio.shape[0], chunk)]
    flushed = session.flush()
    pieces.append(flushed)
    streamed = np.concatenate([piece for piece in pieces if piece.size]) if any(piece.size for piece in pieces) else np.zeros(0, dtype=np.float32)
    return streamed, int(session.pending.size), flushed


def _offline(model, audio: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        decoded = model(torch.from_numpy(np.ascontiguousarray(audio)).view(1, 1, -1))
    return decoded[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)


def _material(audio: np.ndarray, length: int) -> np.ndarray:
    if length <= audio.shape[0]:
        return np.asarray(audio[:length], dtype=np.float32)
    repeats = int(np.ceil(length / audio.shape[0]))
    return np.tile(audio, repeats)[:length].astype(np.float32, copy=False)


def _block(audio: np.ndarray, start: int, count: int, speech_samples: int, silence_seconds: int | None) -> np.ndarray:
    indexes = np.arange(start, start + count)
    block = np.zeros(count, dtype=np.float32)
    if silence_seconds is None:
        speech = indexes < speech_samples
    else:
        silence_end = speech_samples + silence_seconds * SAMPLE_RATE
        speech = (indexes < speech_samples) | (indexes >= silence_end)
    if np.any(speech):
        block[speech] = audio[indexes[speech] % audio.shape[0]]
    return block


def _conditions(pool: list[dict]) -> dict:
    by_rms = sorted(pool, key=lambda clip: clip["rms"])
    by_onset = sorted(pool, key=lambda clip: clip["onset_rate"], reverse=True)
    width = max(2, len(by_rms) // 4)
    middle = max(0, len(by_rms) // 2 - 1)
    buckets = {"quiet": by_rms[:width], "normal": by_rms[middle : middle + width], "fast": by_onset}
    used = set()
    chosen = {}
    for name, bucket in buckets.items():
        picks = []
        for clip in bucket:
            if clip["sha256"] in used:
                continue
            picks.append(clip)
            used.add(clip["sha256"])
            if len(picks) == 2:
                break
        chosen[name] = picks
    return chosen


def _clips(checked) -> list[dict]:
    clips = []
    for row in checked["rows"]["validation"]:
        if row["language"] not in ("hindi", "english"):
            continue
        audio = _read(Path(row["path"]))
        if audio.size < MIN_SAMPLES:
            continue
        audio = np.asarray(audio[:MAX_SAMPLES], dtype=np.float32)
        clips.append({
            "language": row["language"],
            "sha256": row["converted_sha256"],
            "audio": audio,
            "rms": _rms(audio),
            "onset_rate": _onset_rate(audio),
        })
    return clips


def _onset_rate(audio: np.ndarray) -> float:
    hop = 480
    energies = [_rms(audio[start : start + hop]) for start in range(0, max(audio.shape[0] - hop, 0), hop)]
    if len(energies) < 2:
        return 0.0
    threshold = float(np.median(energies))
    peaks = sum(previous < threshold <= current for previous, current in zip(energies, energies[1:]))
    return peaks / (audio.shape[0] / SAMPLE_RATE)


def _stabilized(sessions: dict) -> dict:
    result = {}
    for name in ("five_minutes_speech", "fifteen_minutes_speech_then_silence", "thirty_minutes_speech_silence_speech"):
        points = [point["rss_bytes"] for point in sessions[name]["rss_samples"]]
        if len(points) < 4:
            result[name] = None
            continue
        mid = points[len(points) // 2]
        result[name] = {
            "first_rss_bytes": points[0],
            "mid_rss_bytes": mid,
            "last_rss_bytes": points[-1],
            "growth_after_mid_bytes": int(points[-1] - mid),
            "total_growth_bytes": int(points[-1] - points[0]),
        }
    return result


def _pair_max_abs(left: np.ndarray, right: np.ndarray) -> float:
    limit = min(left.shape[0], right.shape[0])
    if left.shape[0] != right.shape[0]:
        return float("inf")
    if limit == 0:
        return 0.0
    return float(np.max(np.abs(left[:limit] - right[:limit])))


def _sha_audio(samples: np.ndarray) -> str:
    import hashlib

    payload = np.ascontiguousarray(samples, dtype=np.float32).tobytes()
    return hashlib.sha256(payload).hexdigest()


def _current_rss() -> int:
    output = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True)
    return int(output.strip()) * 1024


def _du(path: Path) -> int:
    output = subprocess.check_output(["du", "-sk", str(path)], text=True)
    return int(output.split()[0]) * 1024


def _csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
