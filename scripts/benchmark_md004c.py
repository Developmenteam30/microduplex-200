"""MD-004C feasibility measurements.

Does not train, does not edit the streaming adapter, and does not write MD-004 or MD-004B files.
Listening scores are left empty. No device test is invented.
"""

from __future__ import annotations

import csv
import json
import os
import random
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from encodec import __version__ as ENCODEC_VERSION
from encodec.model import EncodecModel
from microduplex.c3_guard import file_sha256
from microduplex.codec_eval import scale_audit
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

CHUNK_MS = (20, 40, 60, 80, 120, 160, 240, 320)
LATENCY_PER_LANGUAGE = 12
SEED = 20261203
CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
ADAPTER = ROOT / "microduplex" / "encodec_stream.py"
PACKAGE_LIMIT = 200_000_000
LISTENING = ROOT / "reports" / "md004c" / "listening"


def main() -> int:
    before = _hashes()
    adapter_before = file_sha256(ADAPTER)
    if _protection_issues(before):
        print(json.dumps({"refusing": _protection_issues(before)}))
        return 2
    checked = precheck(ROOT)
    if not checked["ok"]:
        print(json.dumps({"precheck_failed": checked["issues"]}))
        return 2
    clips = _clips(checked)
    latency_clips = _spread(clips, LATENCY_PER_LANGUAGE)
    print(f"latency clips {len(latency_clips)} of {len(clips)}", flush=True)
    default_threads = torch.get_num_threads()
    load_started = time.perf_counter()
    model = EncodecModel.encodec_model_24khz()
    load_seconds = time.perf_counter() - load_started
    model.set_target_bandwidth(6.0)
    model.eval()
    prime = priming_samples(model)
    try:
        latency = _latency(model, latency_clips, prime)
        stability = _stability(model, latency_clips[0]["audio"], prime)
        optimization = _optimization(model, latency_clips[:4], default_threads)
    finally:
        torch.set_num_threads(default_threads)
    listening = _listening(model, clips)
    if file_sha256(ADAPTER) != adapter_before or _hashes() != before:
        print(json.dumps({"refusing": "a protected file changed"}))
        return 2
    smallest = _smallest_realtime(latency)
    common = {
        "encodec_version": ENCODEC_VERSION,
        "bandwidth_kbps": 6.0,
        "adapter_sha256": adapter_before,
        "adapter_modified": False,
        "checkpoint_bytes": CHECKPOINT.stat().st_size,
        "training_performed": False,
        "test_split_used": False,
        "hashes_unchanged": True,
        "hashes": before,
        "desktop_only": True,
        "device_name": "Apple M1 MacBook Air, CPython x86_64 under Rosetta",
        "default_threads": default_threads,
        "load_seconds": load_seconds,
        "priming_samples": prime,
        "priming_ms": prime / SAMPLE_RATE * 1000.0,
        "hop_samples": int(model.encoder.hop_length),
        "latency_clip_count": len(latency_clips),
        "validation_clip_count": len(clips),
    }
    _write(ROOT / "reports" / "md004c_latency_metrics.json", {**common, "chunks": latency, "smallest_realtime_chunk_ms": smallest})
    _write(ROOT / "reports" / "md004c_device_metrics.json", _devices(common, latency, smallest))
    _write(ROOT / "reports" / "md004c_resource_metrics.json", _resources(model, common, optimization, smallest))
    _write(ROOT / "reports" / "md004c_stability_metrics.json", {**common, "tests": stability})
    _write_listening_csv(listening)
    print(json.dumps({"wrote": "md004c", "smallest_realtime_chunk_ms": smallest, "listeners": 0}))
    return 0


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
            "path": str(row["path"]),
            "sha256": row["converted_sha256"],
            "audio": audio,
            "rms": _rms(audio),
            "onset_rate": _onset_rate(audio),
        })
    return clips


def _spread(clips: list[dict], per_language: int) -> list[dict]:
    chosen = []
    for language in ("hindi", "english"):
        pool = [clip for clip in clips if clip["language"] == language]
        pool.sort(key=lambda clip: clip["sha256"])
        if len(pool) <= per_language:
            chosen.extend(pool)
            continue
        step = len(pool) / per_language
        chosen.extend(pool[int(index * step)] for index in range(per_language))
    return chosen


def _latency(model, clips, prime: int) -> dict:
    report = {}
    for chunk_ms in CHUNK_MS:
        chunk = int(round(chunk_ms * SAMPLE_RATE / 1000))
        grouped = {language: [] for language in ("hindi", "english")}
        rss_before = _current_rss()
        for clip in clips:
            offline = _offline(model, clip["audio"])
            streamed, timing = _push_all(model, clip["audio"], chunk)
            grouped[clip["language"]].append(_compare(clip["audio"], offline, streamed, timing, chunk, prime))
        report[str(chunk_ms)] = {
            "chunk_ms": chunk_ms,
            "chunk_samples": chunk,
            "buffering_delay_ms": chunk_ms,
            "algorithmic_lookahead_ms": prime / SAMPLE_RATE * 1000.0,
            "languages": {language: _mean_rows(rows) for language, rows in grouped.items()},
            "current_rss_before_bytes": rss_before,
            "current_rss_after_bytes": _current_rss(),
            "peak_rss_bytes": _peak_rss(),
        }
        both = [report[str(chunk_ms)]["languages"][language]["steady_state_rtf"] for language in ("hindi", "english")]
        report[str(chunk_ms)]["sustains_realtime"] = all(value is not None and value < 1.0 for value in both)
        print(f"chunk {chunk_ms} realtime {report[str(chunk_ms)]['sustains_realtime']}", flush=True)
    return report


def _push_all(model, audio: np.ndarray, chunk: int):
    return _continue(EncodecStreamSession(model), audio, chunk)


def _continue(session, audio: np.ndarray, chunk: int):
    pieces = []
    first_compute = None
    first_input = None
    steady_time = 0.0
    steady_audio = 0
    started = time.perf_counter()
    fed = 0
    for start in range(0, audio.shape[0], chunk):
        piece = audio[start : start + chunk]
        fed += int(piece.shape[0])
        tick = time.perf_counter()
        output = session.push(piece)
        elapsed = time.perf_counter() - tick
        if output.size and first_compute is None:
            first_compute = time.perf_counter() - started
            first_input = fed
        elif first_compute is not None:
            steady_time += elapsed
            steady_audio += int(piece.shape[0])
        if output.size:
            pieces.append(output)
    tail = session.flush()
    if tail.size:
        pieces.append(tail)
    streamed = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    timing = {
        "first_output_compute_seconds": first_compute,
        "first_output_input_samples": first_input,
        "steady_seconds": steady_time,
        "steady_audio_samples": steady_audio,
        "pending_samples": int(session.pending.size),
        "input_samples": int(session.input_samples),
        "output_samples": int(streamed.shape[0]),
    }
    return streamed, timing


def _compare(reference, offline, streamed, timing, chunk: int, prime: int) -> dict:
    limit = min(reference.shape[0], offline.shape[0], streamed.shape[0])
    difference = streamed[:limit].astype(np.float64) - offline[:limit].astype(np.float64)
    boundaries = list(range(chunk, limit, chunk))
    boundary_error = [abs(float(streamed[index] - offline[index])) for index in boundaries]
    stream_jump = [abs(float(streamed[index] - streamed[index - 1])) for index in boundaries]
    offline_jump = [abs(float(offline[index] - offline[index - 1])) for index in boundaries]
    steady_audio = timing["steady_audio_samples"] / SAMPLE_RATE
    first_samples = timing["first_output_input_samples"]
    return {
        "length_match": bool(streamed.shape[0] == reference.shape[0] == offline.shape[0]),
        "pending_samples": timing["pending_samples"],
        "correlation_vs_offline": _correlation(offline[:limit], streamed[:limit]),
        "snr_vs_offline_db": scale_audit(offline[:limit], streamed[:limit])["reported_snr_db"],
        "rms_difference_vs_offline": _rms(difference),
        "max_abs_vs_offline": float(np.max(np.abs(difference))) if difference.size else None,
        "boundary_max_abs_vs_offline": max(boundary_error) if boundary_error else None,
        "boundary_jump_gap": max(abs(left - right) for left, right in zip(stream_jump, offline_jump)) if stream_jump else None,
        "initial_buffer_ms": prime / SAMPLE_RATE * 1000.0,
        "first_output_input_ms": None if first_samples is None else first_samples / SAMPLE_RATE * 1000.0,
        "first_output_compute_seconds": timing["first_output_compute_seconds"],
        "end_to_end_algorithmic_delay_ms": None if first_samples is None else first_samples / SAMPLE_RATE * 1000.0,
        "steady_state_rtf": timing["steady_seconds"] / steady_audio if steady_audio else None,
        "steady_state_seconds": timing["steady_seconds"],
    }


def _stability(model, audio: np.ndarray, prime: int) -> dict:
    offline = _offline(model, audio)
    long_audio = np.tile(audio, 15)  # 30 s
    rss = [_current_rss()]
    session = EncodecStreamSession(model)
    pieces = []
    chunk = 1920
    for index, start in enumerate(range(0, long_audio.shape[0], chunk)):
        pieces.append(session.push(long_audio[start : start + chunk]))
        if index % 20 == 0:
            rss.append(_current_rss())
    pieces.append(session.flush())
    rss.append(_current_rss())
    long_out = np.concatenate([piece for piece in pieces if piece.size])
    head = min(audio.shape[0], long_out.shape[0])
    silence = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    silence_out, _timing = _push_all(model, silence, 960)
    speech_then_silence = np.concatenate((audio, silence))
    mixed_offline = _offline(model, speech_then_silence)
    mixed_stream, mixed_timing = _push_all(model, speech_then_silence, 960)
    limit = min(mixed_offline.shape[0], mixed_stream.shape[0])
    abandoned = EncodecStreamSession(model)
    abandoned.push(audio[: SAMPLE_RATE])
    restart_out, _timing = _push_all(model, audio, 960)
    reset_session = EncodecStreamSession(model)
    reset_session.push(audio[:3000])
    reset_session.reset()
    reset_out, _timing = _continue(reset_session, audio, 960)
    other = np.random.default_rng(SEED).standard_normal(audio.shape[0]).astype(np.float32) * 0.05
    isolated = _isolated(model, audio, other)
    partial_audio = audio[:5000]
    partial_offline = _offline(model, partial_audio)
    partial_session = EncodecStreamSession(model)
    partial_pieces = [partial_session.push(partial_audio)]
    partial_pieces.append(partial_session.flush())
    partial_out = np.concatenate([piece for piece in partial_pieces if piece.size])
    partial_limit = min(partial_out.shape[0], partial_offline.shape[0])
    return {
        "long_session_seconds": long_audio.shape[0] / SAMPLE_RATE,
        "long_session_length_match": bool(long_out.shape[0] == long_audio.shape[0]),
        "long_session_head_correlation_vs_offline": _correlation(offline[:head], long_out[:head]),
        "long_session_rss_bytes": rss,
        "rss_growth_bytes": int(rss[-1] - rss[0]),
        "silence_finite": bool(np.isfinite(silence_out).all()),
        "silence_max_abs": float(np.max(np.abs(silence_out))) if silence_out.size else None,
        "speech_to_silence_correlation": _correlation(mixed_offline[:limit], mixed_stream[:limit]),
        "speech_to_silence_finite": bool(np.isfinite(mixed_stream).all()),
        "speech_to_silence_pending": mixed_timing["pending_samples"],
        "abrupt_stop_then_new_session_correlation": _correlation(offline, restart_out[: offline.shape[0]]),
        "reset_correlation": _correlation(offline, reset_out[: offline.shape[0]]),
        "isolated_session_correlation": isolated["correlation"],
        "isolated_session_max_abs": isolated["max_abs"],
        "partial_final_chunk_samples": 5000,
        "partial_emitted_samples": int(partial_out.shape[0]),
        "partial_pending_samples": int(partial_session.pending.size),
        "partial_prefix_correlation": _correlation(partial_offline[:partial_limit], partial_out[:partial_limit]),
        "partial_tail_emitted": bool(partial_out.shape[0] == partial_audio.shape[0]),
        "non_finite_count": int(np.size(long_out) - np.isfinite(long_out).sum()) if long_out.size else 0,
    }


def _isolated(model, audio, other) -> dict:
    offline = _offline(model, audio)
    left = EncodecStreamSession(model)
    right = EncodecStreamSession(model)
    head = left.push(audio[:2240])
    right.push(other[:2240])
    rest, _timing = _continue(left, audio[2240:], 960)
    streamed = np.concatenate((head, rest)) if rest.size else head
    limit = min(offline.shape[0], streamed.shape[0])
    difference = streamed[:limit] - offline[:limit]
    return {
        "correlation": _correlation(offline[:limit], streamed[:limit]),
        "max_abs": float(np.max(np.abs(difference))) if difference.size else None,
    }


def _optimization(model, clips, default_threads: int) -> dict:
    chunk = 1920
    baseline = _timed_quality(model, clips, chunk)
    threads = {}
    for count in (1, 2, 4, 8):
        torch.set_num_threads(count)
        threads[str(count)] = _timed_quality(model, clips, chunk)
    torch.set_num_threads(default_threads)
    mkldnn_available = bool(getattr(torch.backends, "mkldnn", None) and torch.backends.mkldnn.is_available())
    mkldnn = {"available": mkldnn_available}
    if mkldnn_available:
        previous = torch.backends.mkldnn.enabled
        torch.backends.mkldnn.enabled = False
        mkldnn["disabled"] = _timed_quality(model, clips, chunk)
        torch.backends.mkldnn.enabled = previous
    quantized = _quantized_probe(model, clips)
    return {
        "baseline_threads": default_threads,
        "baseline": baseline,
        "thread_counts": threads,
        "mkldnn": mkldnn,
        "dynamic_quantization": quantized,
        "adapter_allocations_not_rewritten": [
            "pending numpy concatenate on each push",
            "new session tensors for convolution and LSTM state",
            "torch.from_numpy copy into a 1x1xT tensor per drained hop",
        ],
    }


def _timed_quality(model, clips, chunk: int) -> dict:
    rows = []
    for clip in clips:
        offline = _offline(model, clip["audio"])
        started = time.perf_counter()
        streamed, _timing = _push_all(model, clip["audio"], chunk)
        elapsed = time.perf_counter() - started
        limit = min(offline.shape[0], streamed.shape[0])
        rows.append({
            "rtf": elapsed / (clip["audio"].shape[0] / SAMPLE_RATE),
            "correlation_vs_offline": _correlation(offline[:limit], streamed[:limit]),
            "max_abs_vs_offline": float(np.max(np.abs(streamed[:limit] - offline[:limit]))),
        })
    return _mean_rows(rows) | {"clips": len(rows)}


def _quantized_probe(model, clips) -> dict:
    references = [_offline(model, clip["audio"]) for clip in clips]
    try:
        second = EncodecModel.encodec_model_24khz()
        second.set_target_bandwidth(6.0)
        second.eval()
        quantized = torch.quantization.quantize_dynamic(second, {torch.nn.LSTM, torch.nn.Linear}, dtype=torch.qint8)
    except Exception as exc:
        return {"ran": False, "error": f"{type(exc).__name__}: {exc}", "quality_measured": False}
    rows = []
    try:
        for clip, reference in zip(clips, references):
            with torch.no_grad():
                output = quantized(torch.from_numpy(np.ascontiguousarray(clip["audio"])).view(1, 1, -1))
            decoded = output[0, 0].detach().cpu().numpy()
            limit = min(reference.shape[0], decoded.shape[0])
            rows.append({
                "correlation_vs_baseline": _correlation(reference[:limit], decoded[:limit]),
                "max_abs_vs_baseline": float(np.max(np.abs(decoded[:limit] - reference[:limit]))),
            })
    except Exception as exc:
        return {"ran": False, "error": f"{type(exc).__name__}: {exc}", "quality_measured": False}
    return {"ran": True, "quality_measured": True, "dtype": "qint8", "modules": ["LSTM", "Linear"], **_mean_rows(rows)}


def _listening(model, clips) -> list[dict]:
    LISTENING.mkdir(parents=True, exist_ok=True)
    choices = []
    for language in ("hindi", "english"):
        pool = [clip for clip in clips if clip["language"] == language]
        for condition, selected in _conditions(pool).items():
            for clip in selected[:2]:
                choices.append((language, condition, clip))
    order = list(enumerate(choices))
    random.Random(SEED).shuffle(order)
    rows = []
    key = []
    for blind_index, (language, condition, clip) in order:
        blind_id = f"L{blind_index + 1:03d}"
        reconstruction, _timing = _push_all(model, clip["audio"], 1920)
        source = LISTENING / f"{blind_id}-x.wav"
        other = LISTENING / f"{blind_id}-y.wav"
        swap = random.Random(SEED + blind_index).randrange(2) == 1
        source_audio = clip["audio"][: reconstruction.shape[0]]
        restored = reconstruction[: clip["audio"].shape[0]]
        if swap:
            _write_wav(source, restored)
            _write_wav(other, source_audio)
            roles = {"x": "reconstruction", "y": "source"}
        else:
            _write_wav(source, source_audio)
            _write_wav(other, restored)
            roles = {"x": "source", "y": "reconstruction"}
        rows.append({
            "blind_id": blind_id,
            "listener_id": "",
            "listener_language": "",
            "intelligibility": "",
            "naturalness": "",
            "distortion": "",
            "missing_or_altered": "",
            "overall_preference": "",
        })
        key.append({
            "blind_id": blind_id,
            "language": language,
            "condition": condition,
            "source_sha256": clip["sha256"],
            "x": roles["x"],
            "y": roles["y"],
            "x_path": str(source.relative_to(ROOT)),
            "y_path": str(other.relative_to(ROOT)),
        })
    _write(ROOT / "reports" / "md004c_listening_key.json", {
        "listener_count": 0,
        "scores_recorded": 0,
        "seed": SEED,
        "condition_rule": "quiet = lowest RMS quartile; normal = middle RMS quartile; fast = highest energy-onset rate. Acoustic proxy, not a listener's pace judgment.",
        "items": key,
    })
    return rows


def _conditions(pool: list[dict]) -> dict:
    by_rms = sorted(pool, key=lambda clip: clip["rms"])
    by_onset = sorted(pool, key=lambda clip: clip["onset_rate"], reverse=True)
    quiet_cut = max(2, len(by_rms) // 4)
    mid_start = len(by_rms) // 2 - 1
    buckets = {
        "quiet": by_rms[:quiet_cut],
        "normal": by_rms[max(0, mid_start) : max(0, mid_start) + quiet_cut],
        "fast": by_onset,
    }
    used = set()
    chosen = {}
    for name in ("quiet", "normal", "fast"):
        picks = []
        for clip in buckets[name]:
            if clip["sha256"] in used:
                continue
            picks.append(clip)
            used.add(clip["sha256"])
            if len(picks) == 2:
                break
        chosen[name] = picks
    return chosen


def _devices(common, latency, smallest) -> dict:
    return {
        "desktop": {
            "status": "MEASURED",
            "name": common["device_name"],
            "cpu_count": os.cpu_count(),
            "smallest_realtime_chunk_ms": smallest,
            "chunks": {key: {"sustains_realtime": value["sustains_realtime"], "hindi_steady_rtf": value["languages"]["hindi"]["steady_state_rtf"], "english_steady_rtf": value["languages"]["english"]["steady_state_rtf"]} for key, value in latency.items()},
        },
        "android": {
            "status": "NOT TESTED",
            "reason": "adb devices listed no handset. No APK was installed.",
        },
        "ios": {
            "status": "NOT TESTED",
            "reason": "xcrun listed an iPhone as offline. No app was installed or run. Simulators were not used as a stand-in.",
        },
    }


def _resources(model, common, optimization, smallest) -> dict:
    def nbytes(tensors) -> int:
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)

    state = model.state_dict()
    quantizer = sum(tensor.numel() * tensor.element_size() for name, tensor in state.items() if name.startswith("quantizer"))
    checkpoint = common["checkpoint_bytes"]
    return {
        **{key: common[key] for key in ("checkpoint_bytes", "training_performed", "desktop_only", "adapter_modified")},
        "encoder_parameter_bytes": nbytes(model.encoder.parameters()),
        "decoder_parameter_bytes": nbytes(model.decoder.parameters()),
        "quantizer_parameter_bytes": nbytes(model.quantizer.parameters()),
        "quantizer_buffer_bytes": nbytes(model.quantizer.buffers()) or quantizer,
        "state_dict_bytes": nbytes(state.values()),
        "neural_package_bytes": checkpoint,
        "neural_package_limit_bytes": PACKAGE_LIMIT,
        "remaining_dialogue_budget_bytes": PACKAGE_LIMIT - checkpoint,
        "package_within_200mb": checkpoint < PACKAGE_LIMIT,
        "runtime_not_in_neural_budget": ["torch", "numpy", "encodec"],
        "smallest_baseline_realtime_chunk_ms": smallest,
        "optimization": optimization,
        "int8_quality": "not re-measured; MD-004B naive int8 file was not decoded",
    }


def _smallest_realtime(latency: dict):
    for chunk_ms in CHUNK_MS:
        if latency[str(chunk_ms)]["sustains_realtime"]:
            return chunk_ms
    return None


def _offline(model, audio: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        decoded = model(torch.from_numpy(np.ascontiguousarray(audio)).view(1, 1, -1))
    return decoded[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)


def _onset_rate(audio: np.ndarray) -> float:
    hop = 480
    energies = [_rms(audio[start : start + hop]) for start in range(0, audio.shape[0] - hop, hop)]
    if len(energies) < 2:
        return 0.0
    threshold = float(np.median(energies))
    peaks = sum(previous < threshold <= current for previous, current in zip(energies, energies[1:]))
    return peaks / (audio.shape[0] / SAMPLE_RATE)


def _mean_rows(rows: list[dict]) -> dict:
    summary = {}
    if not rows:
        return summary
    for key in rows[0]:
        values = [row[key] for row in rows if isinstance(row[key], (int, float)) and row[key] is not None and not isinstance(row[key], bool)]
        if values and key != "clips":
            summary[key] = sum(values) / len(values)
    for key in ("length_match",):
        if key in rows[0]:
            summary[key] = all(bool(row[key]) for row in rows)
    if "pending_samples" in rows[0]:
        summary["pending_samples_max"] = max(row["pending_samples"] for row in rows)
    if "max_abs_vs_offline" in rows[0]:
        summary["max_abs_vs_offline_worst"] = max(row["max_abs_vs_offline"] for row in rows)
    return summary


def _current_rss() -> int:
    output = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True)
    return int(output.strip()) * 1024


def _peak_rss() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def _write_listening_csv(rows: list[dict]) -> None:
    path = ROOT / "reports" / "md004c_listening_scores.csv"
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
