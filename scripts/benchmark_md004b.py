"""MD-004B stateful EnCodec streaming measurements.

No training. The test split is not read. MD-004 reports are not written.
"""

from __future__ import annotations

import csv
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from encodec import __version__ as ENCODEC_VERSION
from encodec.model import EncodecModel
from microduplex.codec_eval import scale_audit, stoi_pair
from microduplex.encodec_stream import EncodecStreamSession, architecture_facts, priming_samples
from scripts.benchmark_md004 import (  # noqa: E402
    MAX_SAMPLES,
    MIN_SAMPLES,
    SAMPLE_RATE,
    _correlation,
    _hashes,
    _metrics,
    _peak_rss,
    _protection_issues,
    _read,
    _rms,
    _write_wav,
)
from microduplex.fleurs_train import precheck

CHUNK_MS = (20, 40, 80, 160, 320)
CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
LISTENING = ROOT / "reports" / "md004b" / "listening"
PACKAGE_LIMIT = 200_000_000


def main() -> int:
    before = _hashes()
    if _protection_issues(before):
        print(json.dumps({"refusing": _protection_issues(before)}))
        return 2
    checked = precheck(ROOT)
    if not checked["ok"]:
        print(json.dumps({"precheck_failed": checked["issues"]}))
        return 2
    clips = []
    for row in checked["rows"]["validation"]:
        if row["language"] not in ("hindi", "english"):
            continue
        audio = _read(Path(row["path"]))
        if audio.size < MIN_SAMPLES:
            continue
        clips.append({**row, "audio": np.asarray(audio[:MAX_SAMPLES], dtype=np.float32)})
    print(f"validation clips {len(clips)}", flush=True)
    load_started = time.perf_counter()
    model = EncodecModel.encodec_model_24khz()
    load_seconds = time.perf_counter() - load_started
    model.set_target_bandwidth(6.0)
    model.eval()
    facts = architecture_facts(model)
    offline = {}
    offline_wall = 0.0
    for index, clip in enumerate(clips, start=1):
        started = time.perf_counter()
        offline[id(clip["audio"])] = _offline(model, clip["audio"])
        offline_wall += time.perf_counter() - started
        if index % 40 == 0:
            print(f"offline {index}", flush=True)
    streaming = {}
    for chunk_ms in CHUNK_MS:
        streaming[str(chunk_ms)] = _stream_chunk(model, clips, offline, chunk_ms)
        print(f"chunk {chunk_ms} ms max_abs {streaming[str(chunk_ms)]['max_abs_vs_offline']}", flush=True)
    resources = _resources(model, clips, offline, load_seconds, offline_wall)
    _listening(model, clips)
    if _hashes() != before:
        print(json.dumps({"refusing": "a protected file changed"}))
        return 2
    common = {
        "encodec_version": ENCODEC_VERSION,
        "bandwidth_kbps": 6.0,
        "checkpoint": str(CHECKPOINT),
        "checkpoint_bytes": CHECKPOINT.stat().st_size if CHECKPOINT.is_file() else None,
        "sample_rate": SAMPLE_RATE,
        "window_samples": MAX_SAMPLES,
        "minimum_samples": MIN_SAMPLES,
        "clips": {"hindi": sum(clip["language"] == "hindi" for clip in clips), "english": sum(clip["language"] == "english" for clip in clips)},
        "test_split_used": False,
        "training_performed": False,
        "hashes_unchanged": True,
        "hashes": before,
        "architecture": facts,
    }
    _write(ROOT / "reports" / "md004b_streaming_metrics.json", {**common, "chunk_ms": streaming})
    _write(ROOT / "reports" / "md004b_resource_metrics.json", {**common, "resources": resources})
    print(json.dumps({"wrote": "md004b", "hashes_unchanged": True}))
    return 0


def _stream_chunk(model, clips, offline, chunk_ms: int) -> dict:
    chunk = int(round(chunk_ms * SAMPLE_RATE / 1000))
    started_cpu = _cpu_seconds()
    wall_started = time.perf_counter()
    rss_before = _peak_rss()
    grouped = {language: [] for language in ("hindi", "english")}
    for index, clip in enumerate(clips, start=1):
        reference = clip["audio"]
        target = offline[id(reference)]
        streamed, timing = _push_all(model, reference, chunk)
        grouped[clip["language"]].append(_compare(reference, target, streamed, timing, chunk))
        if index % 40 == 0:
            print(f"stream {chunk_ms} {index}", flush=True)
    wall = time.perf_counter() - wall_started
    cpu = _cpu_seconds() - started_cpu
    audio_seconds = sum(clip["audio"].shape[0] for clip in clips) / SAMPLE_RATE
    per_language = {language: _summarize(items) for language, items in grouped.items()}
    max_abs = max(item["max_abs_vs_offline"] for items in grouped.values() for item in items)
    return {
        "chunk_samples": chunk,
        "chunk_ms": chunk_ms,
        "buffering_delay_ms": chunk_ms,
        "algorithmic_lookahead_samples": priming_samples(model),
        "algorithmic_lookahead_ms": priming_samples(model) / SAMPLE_RATE * 1000.0,
        "languages": per_language,
        "max_abs_vs_offline": max_abs,
        "streaming_matches_offline": bool(max_abs < 1e-4),
        "wall_seconds": wall,
        "audio_seconds": audio_seconds,
        "real_time_factor": wall / audio_seconds if audio_seconds else None,
        "cpu_seconds": cpu,
        "cpu_over_wall": cpu / wall if wall else None,
        "peak_rss_bytes": _peak_rss(),
        "peak_rss_before_bytes": rss_before,
    }


def _push_all(model, audio: np.ndarray, chunk: int):
    session = EncodecStreamSession(model)
    pieces = []
    first_wall = None
    first_audio_samples = None
    wall = 0.0
    fed = 0
    for start in range(0, audio.shape[0], chunk):
        piece = audio[start : start + chunk]
        fed += int(piece.shape[0])
        started = time.perf_counter()
        output = session.push(piece)
        elapsed = time.perf_counter() - started
        wall += elapsed
        if output.size and first_wall is None:
            first_wall = wall
            first_audio_samples = fed
        if output.size:
            pieces.append(output)
    flush_started = time.perf_counter()
    tail = session.flush()
    wall += time.perf_counter() - flush_started
    if tail.size:
        pieces.append(tail)
    streamed = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
    timing = {
        "wall_seconds": wall,
        "first_output_compute_seconds": first_wall,
        "first_output_input_samples": first_audio_samples,
        "pending_samples": int(session.pending.size),
        "input_samples": session.input_samples,
        "output_samples": int(streamed.shape[0]),
    }
    return streamed, timing


def _compare(reference, offline, streamed, timing, chunk: int) -> dict:
    limit = min(reference.shape[0], offline.shape[0], streamed.shape[0])
    quality = _metrics(reference[:limit], streamed[:limit], timing["wall_seconds"])
    difference = streamed[:limit] - offline[:limit]
    boundaries = list(range(chunk, limit, chunk))
    boundary_error = [abs(float(streamed[pos] - offline[pos])) for pos in boundaries]
    stream_jump = [abs(float(streamed[pos] - streamed[pos - 1])) for pos in boundaries]
    offline_jump = [abs(float(offline[pos] - offline[pos - 1])) for pos in boundaries]
    return {
        **quality,
        "length_match": bool(streamed.shape[0] == reference.shape[0] == offline.shape[0]),
        "pending_samples": timing["pending_samples"],
        "correlation_vs_offline": _correlation(offline[:limit], streamed[:limit]),
        "snr_vs_offline_db": scale_audit(offline[:limit], streamed[:limit])["reported_snr_db"],
        "rms_difference_vs_offline": _rms(difference),
        "max_abs_vs_offline": float(np.max(np.abs(difference))) if difference.size else None,
        "boundary_max_abs_vs_offline": max(boundary_error) if boundary_error else None,
        "boundary_max_jump": max(stream_jump) if stream_jump else None,
        "offline_boundary_max_jump": max(offline_jump) if offline_jump else None,
        "first_output_compute_seconds": timing["first_output_compute_seconds"],
        "first_output_input_ms": None if timing["first_output_input_samples"] is None else timing["first_output_input_samples"] / SAMPLE_RATE * 1000.0,
        "stoi_valid": quality["stoi"] is not None,
    }


def _summarize(items: list[dict]) -> dict:
    keys = [
        "snr_db", "stoi", "estoi", "correlation", "rms_ratio", "real_time_factor",
        "correlation_vs_offline", "snr_vs_offline_db", "rms_difference_vs_offline",
        "max_abs_vs_offline", "boundary_max_abs_vs_offline", "boundary_max_jump",
        "offline_boundary_max_jump", "first_output_compute_seconds", "first_output_input_ms",
    ]
    summary = {}
    for key in keys:
        values = [item[key] for item in items if item[key] is not None]
        summary[key] = sum(values) / len(values) if values else None
    summary["clips"] = len(items)
    summary["length_matches"] = sum(bool(item["length_match"]) for item in items)
    summary["pending_samples_max"] = max(item["pending_samples"] for item in items)
    summary["stoi_valid_clips"] = sum(item["stoi"] is not None for item in items)
    summary["max_abs_vs_offline_worst"] = max(item["max_abs_vs_offline"] for item in items)
    return summary


def _resources(model, clips, offline, load_seconds: float, offline_wall: float) -> dict:
    def parameter_bytes(module) -> int:
        return sum(parameter.numel() * parameter.element_size() for parameter in module.parameters())

    encoder_bytes = parameter_bytes(model.encoder)
    decoder_bytes = parameter_bytes(model.decoder)
    quantizer_bytes = parameter_bytes(model.quantizer)
    rss_after_load = _peak_rss()
    probe = clips[0]["audio"][:3200]
    session = EncodecStreamSession(model)
    session.push(probe)
    encoder_rss = _peak_rss()
    with torch.no_grad():
        latent = model.encoder(torch.from_numpy(probe).view(1, 1, -1))
        _codes = model.quantizer.encode(latent, model.frame_rate, model.bandwidth)
        _audio = model.decoder(model.quantizer.decode(_codes.transpose(0, 1)))
    combined_rss = _peak_rss()
    int8_path = ROOT / "reports" / "md004b" / "encodec_24khz.int8.pt"
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for name, tensor in model.state_dict().items():
        if not tensor.dtype.is_floating_point:
            continue
        scale = tensor.detach().abs().max().clamp(min=1e-8) / 127
        payload[name] = {
            "values": torch.clamp(torch.round(tensor.detach() / scale), -127, 127).to(torch.int8).cpu(),
            "scale": scale.cpu(),
        }
    torch.save(payload, int8_path)
    checkpoint_bytes = CHECKPOINT.stat().st_size if CHECKPOINT.is_file() else None
    return {
        "load_seconds": load_seconds,
        "offline_wall_seconds": offline_wall,
        "offline_real_time_factor": offline_wall / (sum(clip["audio"].shape[0] for clip in clips) / SAMPLE_RATE),
        "encoder_parameter_bytes": encoder_bytes,
        "decoder_parameter_bytes": decoder_bytes,
        "quantizer_parameter_bytes": quantizer_bytes,
        "weight_bytes": encoder_bytes + decoder_bytes + quantizer_bytes,
        "encoder_parameters": sum(parameter.numel() for parameter in model.encoder.parameters()),
        "decoder_parameters": sum(parameter.numel() for parameter in model.decoder.parameters()),
        "quantizer_parameters": sum(parameter.numel() for parameter in model.quantizer.parameters()),
        "peak_rss_after_load_bytes": rss_after_load,
        "peak_rss_after_encoder_session_bytes": encoder_rss,
        "peak_rss_after_combined_forward_bytes": combined_rss,
        "process_peak_rss_bytes": _peak_rss(),
        "naive_int8_bytes": int8_path.stat().st_size,
        "naive_int8_quality_measured": False,
        "naive_int8_runtime": False,
        "checkpoint_bytes": checkpoint_bytes,
        "neural_package_bytes": checkpoint_bytes,
        "neural_package_limit_bytes": PACKAGE_LIMIT,
        "remaining_budget_bytes": None if checkpoint_bytes is None else PACKAGE_LIMIT - checkpoint_bytes,
        "package_within_200mb": bool(checkpoint_bytes is not None and checkpoint_bytes < PACKAGE_LIMIT),
        "runtime_dependencies_not_in_neural_budget": ["torch", "numpy", "encodec"],
        "desktop_only": True,
        "device": "cpu",
    }


def _listening(model, clips) -> None:
    LISTENING.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "reports" / "md004b_listening_manifest.csv"
    rows = []
    for chunk_ms in (20, 80):
        chunk = int(round(chunk_ms * SAMPLE_RATE / 1000))
        for language in ("hindi", "english"):
            pool = [clip for clip in clips if clip["language"] == language]
            chosen = [pool[0], pool[len(pool) // 2]]
            for index, clip in enumerate(chosen):
                streamed, _timing = _push_all(model, clip["audio"], chunk)
                sample_id = f"encodec-6kbps-{chunk_ms}ms-{language}-{index:02d}"
                source = LISTENING / f"{sample_id}-source.wav"
                restored = LISTENING / f"{sample_id}-reconstruction.wav"
                _write_wav(source, clip["audio"][: streamed.shape[0]])
                _write_wav(restored, streamed[: clip["audio"].shape[0]])
                for role, path in (("source", source), ("reconstruction", restored)):
                    rows.append({
                        "sample_id": sample_id,
                        "language": language,
                        "role": role,
                        "chunk_ms": chunk_ms,
                        "path": str(path.relative_to(ROOT)),
                        "intelligibility": "",
                        "content": "",
                        "prosody": "",
                        "speaker": "",
                        "listener_score": "",
                    })
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _offline(model, audio: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        decoded = model(torch.from_numpy(np.ascontiguousarray(audio)).view(1, 1, -1))
    return decoded[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)


def _cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime + usage.ru_stime)


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
