"""Evaluate one saved FLEURS codec checkpoint.

This script loads checkpoints and does not write them back.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.codec_eval import (  # noqa: E402
    best_lag,
    log_spectral_distance,
    scale_audit,
    spectral_convergence,
    stoi_pair,
    waveform_l1,
)
from microduplex.fleurs_train import POLICY, precheck  # noqa: E402
from microduplex.project_gate import project_status  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate one saved codec checkpoint")
    parser.add_argument("--variant", choices=("c1", "c2", "c3"), required=True)
    args = parser.parse_args()
    issues = _integrity(args.variant)
    if issues:
        print(json.dumps({"integrity_failed": issues}))
        return 2
    import torch

    from microduplex.codec.model import HOP, STREAM_CACHE, build_codec, stream_roundtrip
    from microduplex.codec.size import variant_table

    variant = next(row for row in variant_table() if row["id"] == args.variant)
    checkpoint = ROOT / "checkpoints" / "md003b3" / args.variant / "best.pt"
    started = time.perf_counter()
    payload = torch.load(checkpoint, map_location="cpu")
    model = build_codec(variant).eval()
    model.load_state_dict(payload["model"])
    load_seconds = time.perf_counter() - started
    checked = precheck(ROOT)
    if not checked["ok"]:
        print(json.dumps({"integrity_failed": checked["issues"]}))
        return 2
    rows = checked["rows"]["validation"]
    cpu_start = resource.getrusage(resource.RUSAGE_SELF)
    wall_start = time.perf_counter()
    clips = [_score_clip(model, row) for row in rows]
    wall_seconds = time.perf_counter() - wall_start
    cpu_end = resource.getrusage(resource.RUSAGE_SELF)
    streaming = _streaming(model, rows, stream_roundtrip, HOP, STREAM_CACHE)
    export_path = ROOT / "reports" / f"md003b4_{args.variant}.int8.pt"
    export_sha, export_bytes = _write_int8(model, export_path)
    previous = ROOT / "reports" / f"md003b3_{args.variant}.int8.pt"
    report = {
        "experiment_id": "MD-003B4",
        "variant": args.variant,
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_step": payload["step"],
        "checkpoint_seed": payload["seed"],
        "training_steps_completed": 500,
        "checkpoint_modified": False,
        "codec_frozen": False,
        "training_run": False,
        "dataset_revision": checked["revision"],
        "manifests": _manifest_hashes(),
        "accepted_counts": checked["counts"],
        "evaluation_split": "validation",
        "test_used": False,
        "participant_status": project_status()["status"],
        "participant_training_allowed": False,
        "seed": POLICY["seed"],
        "software": _software(),
        "hardware": {"device": "cpu", "note": "Desktop CPU measurement. Not Android or iOS."},
        "window": "up to 16 frames (30720 samples, 1.28 s) from the start of each accepted validation file",
        "snr_definition": "10 log10 of reference energy over unscaled zero-lag error energy",
        "pesq": {"status": "not_used", "reason": "No PESQ implementation checked here supports 24 kHz codec audio."},
        "metrics": _aggregate(clips),
        "snr_audit": _snr_audit(clips),
        "language_signal_levels": _levels(clips),
        "streaming": streaming,
        "runtime": {
            "load_seconds": load_seconds,
            "validation_wall_seconds": wall_seconds,
            "cpu_seconds": (cpu_end.ru_utime - cpu_start.ru_utime) + (cpu_end.ru_stime - cpu_start.ru_stime),
            "cpu_utilization": ((cpu_end.ru_utime - cpu_start.ru_utime) + (cpu_end.ru_stime - cpu_start.ru_stime)) / wall_seconds,
            "peak_rss_bytes": _peak_rss(),
            "host": "desktop CPU, not a phone",
        },
        "package": {
            "int8_path": str(export_path.relative_to(ROOT)),
            "int8_bytes": export_bytes,
            "int8_sha256": export_sha,
            "previous_int8_sha256": _sha(previous),
            "matches_previous_export": export_sha == _sha(previous),
            "encoder_params": variant["encoder_params"],
            "decoder_params": variant["decoder_params"],
            "quantizer_params": variant["quantizer_params"],
            "codebooks_included": True,
            "separate_tokenizer": False,
            "caps_changed": False,
        },
        "human_listening_scored": False,
        "hinglish_evaluated": False,
        "full_duplex_evaluated": False,
        "mobile_evaluated": False,
    }
    destination = ROOT / "reports" / f"md003b4_{args.variant}.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(destination), "clips": len(clips)}))
    return 0


def _integrity(variant: str) -> list[str]:
    issues = []
    hold = project_status()
    if hold["training_allowed"] is not False or hold["recruitment_allowed"] is not False:
        issues.append("participant_gate_not_closed")
    report_path = ROOT / "reports" / f"md003b3_{variant}.json"
    checkpoint = ROOT / "checkpoints" / "md003b3" / variant / "best.pt"
    last = ROOT / "checkpoints" / "md003b3" / variant / "last.pt"
    val_log = ROOT / "reports" / "md003b3" / f"{variant}_val.jsonl"
    train_log = ROOT / "reports" / "md003b3" / f"{variant}_train.jsonl"
    if not report_path.is_file() or not checkpoint.is_file() or not last.is_file():
        return ["missing_checkpoint_or_report"]
    import torch

    payload = torch.load(checkpoint, map_location="cpu")
    last_payload = torch.load(last, map_location="cpu")
    if payload.get("variant") != variant or payload.get("seed") != POLICY["seed"]:
        issues.append("checkpoint_config")
    if last_payload.get("step") != 500:
        issues.append("last_step_not_500")
    rows = [json.loads(line) for line in val_log.read_text().splitlines() if line]
    if any(row.get("purpose") != "selection" for row in rows):
        issues.append("validation_log_not_selection_only")
    best = min(rows, key=lambda row: row["combined_unweighted_language_mean"]["reconstruction_loss"])
    if payload.get("step") != best["step"]:
        issues.append("checkpoint_is_not_the_validation_choice")
    train_rows = [json.loads(line) for line in train_log.read_text().splitlines() if line]
    if len(train_rows) != 500 or {row["language"] for row in train_rows} - {"hindi", "english"}:
        issues.append("train_log_unexpected")
    prior = json.loads(report_path.read_text())
    if prior.get("test_used_for_selection") is not False or prior.get("codec_frozen") is not False:
        issues.append("prior_report_used_test_or_froze")
    hashes = _manifest_hashes()
    if prior["manifests"]["train_sha256"] != hashes["train_sha256"] or prior["manifests"]["evaluation_sha256"] != hashes["evaluation_sha256"]:
        issues.append("manifest_hash_mismatch")
    if prior.get("revision") != "70bb2e84b976b7e960aa89f1c648e09c59f894dd":
        issues.append("revision_mismatch")
    return issues


def _score_clip(model, row: dict) -> dict:
    import torch

    from microduplex.codec.model import HOP

    audio, sample_rate = _read(row["path"])
    frames = min(16, audio.size // HOP)
    used = audio[: frames * HOP]
    waveform = torch.from_numpy(used).view(1, 1, -1)
    with torch.inference_mode():
        prediction, _penalty = model(waveform)
    reconstruction = prediction.squeeze().numpy()
    reference = used[: reconstruction.shape[0]]
    audit = scale_audit(reference, reconstruction)
    short = reference[: min(7680, reference.size)]
    short_reconstruction = reconstruction[: short.size]
    stoi = stoi_pair(reference, reconstruction, sample_rate)
    return {
        "language": row["language"],
        "samples": int(reference.size),
        "duration_seconds": reference.size / sample_rate,
        "aligned": reference.size == reconstruction.size,
        "snr_db": audit["reported_snr_db"],
        "snr_audit": audit,
        "window_7680_snr_db": scale_audit(short, short_reconstruction)["reported_snr_db"],
        "window_7680_audit": scale_audit(short, short_reconstruction),
        "lag": best_lag(reference, reconstruction),
        "log_spectral_distance": log_spectral_distance(reference, reconstruction),
        "spectral_convergence": spectral_convergence(reference, reconstruction),
        "waveform_l1": waveform_l1(reference, reconstruction),
        "stoi": stoi,
        "reference_rms": audit["reference_rms"],
        "reconstruction_rms": audit["reconstruction_rms"],
    }


def _aggregate(clips: list[dict]) -> dict:
    summary = {}
    for language in ("hindi", "english"):
        group = [clip for clip in clips if clip["language"] == language]
        valid = [clip["stoi"] for clip in group if clip["stoi"]["status"] == "valid"]
        summary[language] = {
            "clips": len(group),
            "snr_db": _mean(clip["snr_db"] for clip in group),
            "log_spectral_distance": _mean(clip["log_spectral_distance"] for clip in group),
            "spectral_convergence": _mean(clip["spectral_convergence"] for clip in group),
            "waveform_l1": _mean(clip["waveform_l1"] for clip in group),
            "duration_seconds": _mean(clip["duration_seconds"] for clip in group),
            "alignment_mismatches": sum(not clip["aligned"] for clip in group),
            "median_abs_lag_samples": _median(abs(clip["lag"]["best_lag_samples"]) for clip in group),
            "stoi": _mean(item["stoi"] for item in valid),
            "estoi": _mean(item["estoi"] for item in valid),
            "stoi_valid_clips": len(valid),
            "stoi_status": "valid" if valid else "not_valid",
        }
    return summary


def _snr_audit(clips: list[dict]) -> dict:
    summary = {}
    for language in ("hindi", "english"):
        group = [clip for clip in clips if clip["language"] == language]
        summary[language] = {
            "window_7680_snr_db": _mean(clip["window_7680_snr_db"] for clip in group),
            "reference_rms": _mean(clip["window_7680_audit"]["reference_rms"] for clip in group),
            "reconstruction_rms": _mean(clip["window_7680_audit"]["reconstruction_rms"] for clip in group),
            "optimal_scale": _mean(clip["window_7680_audit"]["optimal_scale"] for clip in group),
            "diagnostic_scaled_snr_db": _mean(clip["window_7680_audit"]["diagnostic_scaled_snr_db"] for clip in group),
            "reported_value_uses_scaling": False,
        }
    return summary


def _levels(clips: list[dict]) -> dict:
    summary = {}
    for language in ("hindi", "english"):
        group = [clip for clip in clips if clip["language"] == language]
        quiet = [clip for clip in group if clip["reference_rms"] < 0.01]
        summary[language] = {
            "reference_rms": _mean(clip["reference_rms"] for clip in group),
            "reconstruction_rms": _mean(clip["reconstruction_rms"] for clip in group),
            "quiet_reference_fraction": len(quiet) / len(group) if group else None,
        }
    return summary


def _streaming(model, rows: list[dict], stream_roundtrip, hop: int, cache_samples: int) -> dict:
    import torch

    results = []
    for language in ("hindi", "english"):
        pool = [row for row in rows if row["language"] == language][:2]
        for row in pool:
            audio, _rate = _read(row["path"])
            used = audio[: hop * 4]
            waveform = torch.from_numpy(used).view(1, 1, -1)
            with torch.inference_mode():
                first_started = time.perf_counter()
                cache = waveform.new_zeros(1, 1, cache_samples)
                window = torch.cat([cache, waveform[..., :hop]], dim=-1)
                codes = model.encode_frames(window)[..., -1:]
                model.decode_frames(codes)
                first_seconds = time.perf_counter() - first_started
                started = time.perf_counter()
                streamed = stream_roundtrip(model, waveform)
                stream_seconds = time.perf_counter() - started
                offline, _penalty = model(waveform)
            length = min(streamed.shape[-1], offline.shape[-1])
            difference = (streamed[..., :length] - offline[..., :length]).abs()
            results.append({
                "language": language,
                "max_abs_difference": float(difference.max()),
                "mean_abs_difference": float(difference.mean()),
                "first_frame_seconds": first_seconds,
                "stream_seconds": stream_seconds,
                "audio_seconds": used.size / 24000,
                "real_time_factor": stream_seconds / (used.size / 24000),
                "per_frame_seconds": stream_seconds / 4,
            })
    return {
        "clips": results,
        "max_abs_difference": max(item["max_abs_difference"] for item in results),
        "mean_real_time_factor": _mean(item["real_time_factor"] for item in results),
        "mean_first_frame_seconds": _mean(item["first_frame_seconds"] for item in results),
        "host": "desktop CPU, not a phone",
        "full_duplex": False,
    }


def _read(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return np.ascontiguousarray(samples), rate


def _write_int8(model, path: Path) -> tuple[str, int]:
    import torch

    payload = {}
    for name, tensor in model.state_dict().items():
        if tensor.dtype.is_floating_point:
            scale = tensor.detach().abs().max().clamp(min=1e-8) / 127
            payload[name] = {
                "values": torch.clamp(torch.round(tensor.detach() / scale), -127, 127).to(torch.int8).cpu(),
                "scale": scale.cpu(),
            }
        else:
            payload[name] = tensor.detach().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return _sha(path), path.stat().st_size


def _manifest_hashes() -> dict:
    return {
        "train": "datasets/external/fleurs/manifest.jsonl",
        "train_sha256": _sha(ROOT / "datasets/external/fleurs/manifest.jsonl"),
        "evaluation": "datasets/external/fleurs/eval_manifest.jsonl",
        "evaluation_sha256": _sha(ROOT / "datasets/external/fleurs/eval_manifest.jsonl"),
    }


def _software() -> dict:
    import torch

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pystoi": "0.4.1",
        "scipy": _scipy_version(),
    }


def _scipy_version() -> str:
    import scipy

    return scipy.__version__


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mean(values) -> float | None:
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def _median(values) -> float | None:
    numbers = sorted(float(value) for value in values)
    if not numbers:
        return None
    middle = len(numbers) // 2
    if len(numbers) % 2:
        return numbers[middle]
    return (numbers[middle - 1] + numbers[middle]) / 2


def _peak_rss() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


if __name__ == "__main__":
    raise SystemExit(main())
