"""Train the FSQ codec without touching C3 or C3-D."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import random
import resource
import sys
import time
import wave
from array import array
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.c3_guard import file_sha256  # noqa: E402
from microduplex.fleurs_train import POLICY, precheck  # noqa: E402
from microduplex.fsq_guard import C3_SHA256, C3D_SHA256, destination_issues  # noqa: E402

C3_PATH = ROOT / "checkpoints" / "md003b3" / "c3" / "best.pt"
C3D_PATH = ROOT / "checkpoints" / "md003c2" / "c3d" / "best.pt"
FRAMES = 16


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the isolated FSQ codec")
    parser.add_argument("--steps", type=int, default=POLICY["steps"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    destination = ROOT / "checkpoints" / "md003d1" / "fsq" / "best.pt"
    issues = destination_issues(destination)
    hashes = {"c3": file_sha256(C3_PATH), "c3d": file_sha256(C3D_PATH)}
    if hashes["c3"] != C3_SHA256 or hashes["c3d"] != C3D_SHA256:
        issues.append("protected_checkpoint_hash_mismatch")
    if issues:
        print(json.dumps({"refusing": issues}))
        return 2
    import torch

    from microduplex.codec.fsq import HOP, LEVELS, FSQCodec, architecture_summary, stream_roundtrip
    from microduplex.codec.objectives import stable_spectral_objective
    from microduplex.codec_eval import log_spectral_distance, scale_audit, stoi_pair, waveform_l1

    checked = precheck(ROOT)
    if not checked["ok"]:
        print(json.dumps({"precheck_failed": checked["issues"]}))
        return 2
    hindi = [row for row in checked["rows"]["train"] if row["language"] == "hindi"]
    english = [row for row in checked["rows"]["train"] if row["language"] == "english"]
    validation = checked["rows"]["validation"]
    torch.manual_seed(POLICY["seed"])
    model = FSQCodec()
    optimizer = torch.optim.Adam(model.parameters(), lr=POLICY["learning_rate"], betas=POLICY["betas"])
    steps = 2 if args.smoke else args.steps
    started = time.perf_counter()
    log_path = ROOT / "reports" / "md003d1" / ("fsq_smoke.jsonl" if args.smoke else "fsq_train.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")
    rng = random.Random(POLICY["seed"])
    selection_rows = {
        language: sorted((row for row in validation if row["language"] == language), key=lambda row: str(row["path"]))[:8]
        for language in ("hindi", "english")
    }
    best_score = float("inf")
    best_state = None
    best_step = steps
    model.train()
    for step in range(1, steps + 1):
        language = "hindi" if step % 2 == 1 else "english"
        pool = hindi if language == "hindi" else english
        waveform = _window(pool[rng.randrange(len(pool))]["path"], rng).unsqueeze(0).unsqueeze(0)
        optimizer.zero_grad(set_to_none=True)
        prediction, _codes = model(waveform)
        loss, stats = stable_spectral_objective(prediction, waveform, prediction.new_zeros(()))
        if not math.isfinite(float(loss.detach())) or not torch.isfinite(model.last_latent).all():
            print(json.dumps({"stopped": "non_finite", "step": step}))
            return 2
        loss.backward()
        if not _grads_finite(model):
            print(json.dumps({"stopped": "non_finite_gradient", "step": step}))
            return 2
        optimizer.step()
        record = {
            "step": step,
            "language": language,
            "loss": float(loss.detach()),
            "quantization_loss": 0.0,
            "latent_abs_max": float(model.last_latent.abs().max()),
            **stats,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if step % 50 == 0 or steps <= 2:
            print(f"fsq step {step} loss {record['loss']:.4f} sc {stats['spectral_convergence']:.4f} silent {stats['silent_frames']}", flush=True)
        if not args.smoke and step % POLICY["validation_every_steps"] == 0:
            score, parts = _selection_score(model, selection_rows)
            print(f"fsq selection {step} {score:.4f} hindi {parts['hindi']:.4f} english {parts['english']:.4f}", flush=True)
            if math.isfinite(score) and score < best_score:
                best_score = score
                best_step = step
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"model": model.state_dict(), "step": best_step, "seed": POLICY["seed"], "experiment": "fsq"}, destination)
    reloaded = FSQCodec()
    reloaded.load_state_dict(torch.load(destination, map_location="cpu")["model"])
    with torch.inference_mode():
        probe = _window(hindi[0]["path"], random.Random(0)).unsqueeze(0).unsqueeze(0)
        prediction, codes = reloaded(probe)
        values = reloaded.quantizer.dequantize(codes)
        roundtrip_ok = torch.allclose(reloaded.quantizer(reloaded.last_latent)[0], values)
        streamed = stream_roundtrip(reloaded, probe)
        stream_diff = float((prediction - streamed).abs().max())
    if file_sha256(C3_PATH) != hashes["c3"] or file_sha256(C3D_PATH) != hashes["c3d"]:
        print(json.dumps({"refusing": ["protected_checkpoint_changed"]}))
        return 2
    summary = architecture_summary()
    report = {
        "experiment": "fsq",
        "smoke": args.smoke,
        "steps": steps,
        "selected_step": best_step,
        "selection_score": None if best_score == float("inf") else best_score,
        "seed": POLICY["seed"],
        "batch_size": 1,
        "frames_per_step": FRAMES,
        "learning_rate": POLICY["learning_rate"],
        "hardware": platform.platform(),
        "training_seconds": time.perf_counter() - started,
        "peak_rss_bytes": _peak_rss(),
        "architecture": summary,
        "checkpoint": str(destination.relative_to(ROOT)),
        "checkpoint_sha256": file_sha256(destination),
        "checkpoint_reloaded": True,
        "quantized_matches_dequantized": bool(roundtrip_ok),
        "offline_vs_streaming_max_abs": stream_diff,
        "protected_hashes": hashes,
        "protected_unchanged": True,
        "codec_frozen": False,
        "test_split_used": False,
        "quantization_loss": 0.0,
    }
    if args.smoke:
        report["latent_utilization"] = _utilization(reloaded, validation[:4])
        path = ROOT / "reports" / "md003d1_smoke.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"report": str(path), "roundtrip": bool(roundtrip_ok), "stream_diff": stream_diff, "rss": report["peak_rss_bytes"]}))
        return 0 if roundtrip_ok and math.isfinite(stream_diff) else 2
    metrics, utilization = _evaluate(model, validation, scale_audit, stoi_pair, log_spectral_distance, waveform_l1)
    report["validation"] = metrics
    report["streaming"] = _latency(model, validation)
    config_path = ROOT / "reports" / "md003d1_fsq_config.json"
    config_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    weights_bytes = _write_int8(model, ROOT / "reports" / "md003d1_fsq.int8.pt")
    report["package_bytes"] = weights_bytes + config_path.stat().st_size
    report["int8_bytes"] = weights_bytes
    report["config_bytes"] = config_path.stat().st_size
    report["human_listening_scored"] = False
    _listening(model, validation)
    (ROOT / "reports" / "md003d1_fsq_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (ROOT / "reports" / "md003d1_latent_utilization.json").write_text(json.dumps(utilization, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"package_bytes": report["package_bytes"], "rss": report["peak_rss_bytes"], "sha": report["checkpoint_sha256"]}))
    return 0


def _selection_score(model, rows: dict) -> tuple[float, dict]:
    import torch
    from microduplex.codec.objectives import stable_spectral_objective

    model.eval()
    parts = {}
    with torch.inference_mode():
        for language, pool in rows.items():
            values = []
            for row in pool:
                waveform = _fixed(row["path"]).unsqueeze(0).unsqueeze(0)
                prediction, _codes = model(waveform)
                loss, _stats = stable_spectral_objective(prediction, waveform, prediction.new_zeros(()))
                values.append(float(loss))
            parts[language] = sum(values) / len(values)
    model.train()
    return 0.5 * (parts["hindi"] + parts["english"]), parts


def _evaluate(model, rows, scale_audit, stoi_pair, log_spectral_distance, waveform_l1):
    import torch
    from microduplex.codec.fsq import HOP, LEVELS
    from microduplex.codec.objectives import stable_spectral_convergence

    model.eval()
    totals = {language: [] for language in ("hindi", "english")}
    counts = [Counter() for _ in LEVELS]
    with torch.inference_mode():
        for row in rows:
            audio = _read(row["path"])
            frames = min(64, audio.size // HOP)
            if frames * HOP < 24000:
                continue
            used = audio[: frames * HOP]
            waveform = torch.from_numpy(used).view(1, 1, -1)
            prediction, codes = model(waveform)
            reconstruction = prediction.squeeze().numpy()
            reference = used[: reconstruction.shape[0]]
            audit = scale_audit(reference, reconstruction)
            intelligibility = stoi_pair(reference, reconstruction, 24000)
            convergence, _silent, _active = stable_spectral_convergence(
                _magnitude(reference),
                _magnitude(reconstruction),
            )
            totals[row["language"]].append({
                "validation_loss": float(torch.nn.functional.l1_loss(prediction, waveform[..., : prediction.shape[-1]])),
                "snr_db": audit["reported_snr_db"],
                "stoi": intelligibility["stoi"] if intelligibility["status"] == "valid" else None,
                "estoi": intelligibility["estoi"] if intelligibility["status"] == "valid" else None,
                "correlation": _correlation(reference, reconstruction),
                "waveform_l1": waveform_l1(reference, reconstruction),
                "spectral_convergence": float(convergence),
            })
            for dimension, level in enumerate(LEVELS):
                counts[dimension].update(int(value) for value in codes[0, dimension].reshape(-1).tolist())
    metrics = {language: _mean(items) | {"clips": len(items)} for language, items in totals.items()}
    return metrics, _utilization_from_counts(counts)


def _utilization(model, rows) -> dict:
    import torch
    from microduplex.codec.fsq import LEVELS

    counts = [Counter() for _ in LEVELS]
    model.eval()
    with torch.inference_mode():
        for row in rows:
            waveform = _fixed(row["path"]).unsqueeze(0).unsqueeze(0)
            _prediction, codes = model(waveform)
            for dimension in range(len(LEVELS)):
                counts[dimension].update(int(value) for value in codes[0, dimension].tolist())
    return _utilization_from_counts(counts)


def _utilization_from_counts(counts: list[Counter]) -> dict:
    from microduplex.codec.fsq import LEVELS

    dimensions = []
    for dimension, (level, counter) in enumerate(zip(LEVELS, counts)):
        total = sum(counter.values()) or 1
        probabilities = [count / total for count in counter.values()]
        entropy = -sum(probability * math.log(probability) for probability in probabilities if probability > 0)
        dimensions.append({
            "dimension": dimension,
            "levels": level,
            "levels_used": len(counter),
            "dead_level_fraction": 1 - len(counter) / level,
            "perplexity": math.exp(entropy),
            "entropy_nats": entropy,
            "histogram": {str(code): count for code, count in sorted(counter.items())},
        })
    used = [item["levels_used"] / item["levels"] for item in dimensions]
    return {"dimensions": dimensions, "mean_level_fraction_used": sum(used) / len(used)}


def _latency(model, rows) -> dict:
    import torch
    from microduplex.codec.fsq import HOP, stream_roundtrip

    audio = None
    for row in rows:
        candidate = _read(row["path"])
        if candidate.size >= HOP * 64:
            audio = candidate[: HOP * 64]
            break
    waveform = torch.from_numpy(audio).view(1, 1, -1)
    model.eval()
    with torch.inference_mode():
        model.encode_frames(waveform)
        started = time.perf_counter()
        codes = model.encode_frames(waveform)
        encode_seconds = time.perf_counter() - started
        started = time.perf_counter()
        offline = model.decode_frames(codes)
        decode_seconds = time.perf_counter() - started
        streamed = stream_roundtrip(model, waveform)
    return {
        "samples": int(audio.size),
        "encode_seconds": encode_seconds,
        "decode_seconds": decode_seconds,
        "offline_vs_streaming_max_abs": float((offline - streamed).abs().max()),
        "host": "desktop CPU, not a phone",
        "full_duplex": False,
    }


def _listening(model, rows) -> None:
    import torch
    from microduplex.codec.fsq import HOP

    raw = ROOT / "reports" / "md003d1" / "listening"
    raw.mkdir(parents=True, exist_ok=True)
    model.eval()
    manifest = []
    for language in ("hindi", "english"):
        pool = [row for row in rows if row["language"] == language]
        for index, row in enumerate((pool[0], pool[len(pool) // 2])):
            audio = _read(row["path"])[: HOP * 64]
            waveform = torch.from_numpy(audio).view(1, 1, -1)
            with torch.inference_mode():
                prediction, _codes = model(waveform)
            sample_id = f"{language}-{index:02d}"
            source = raw / f"{sample_id}-source.wav"
            reconstruction = raw / f"{sample_id}-reconstruction.wav"
            _write_wav(source, audio[: prediction.shape[-1]])
            _write_wav(reconstruction, prediction.squeeze().numpy())
            manifest.append({"sample_id": sample_id, "language": language, "role": "source", "path": str(source.relative_to(ROOT))})
            manifest.append({"sample_id": sample_id, "language": language, "role": "reconstruction", "path": str(reconstruction.relative_to(ROOT)), "listener_score": ""})
    with (ROOT / "reports" / "md003d1_listening_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "language", "role", "path", "listener_score"])
        writer.writeheader()
        for row in manifest:
            row.setdefault("listener_score", "")
            writer.writerow(row)


def _magnitude(samples) -> "torch.Tensor":
    import torch

    window = torch.hann_window(1024)
    tensor = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32))
    return torch.stft(tensor, 1024, 256, window=window, return_complex=True).abs()


def _write_int8(model, path: Path) -> int:
    import torch

    payload = {}
    for name, tensor in model.state_dict().items():
        if not tensor.dtype.is_floating_point:
            continue
        scale = tensor.detach().abs().max().clamp(min=1e-8) / 127
        payload[name] = {"values": torch.clamp(torch.round(tensor.detach() / scale), -127, 127).to(torch.int8).cpu(), "scale": scale.cpu()}
    torch.save(payload, path)
    return path.stat().st_size


def _grads_finite(model) -> bool:
    import torch

    for parameter in model.parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            return False
    return True


def _window(path: Path, rng: random.Random):
    import torch
    from microduplex.codec.fsq import HOP

    with wave.open(str(path), "rb") as handle:
        raw = handle.readframes(handle.getnframes())
    samples = torch.frombuffer(bytearray(raw), dtype=torch.int16).float().div(32768)
    need = HOP * FRAMES
    if samples.numel() <= need:
        samples = torch.nn.functional.pad(samples, (0, max(0, need - samples.numel())))
        start = 0
    else:
        start = rng.randrange(0, samples.numel() - need + 1) // HOP * HOP
    return samples[start:start + need]


def _fixed(path: Path):
    import torch
    from microduplex.codec.fsq import HOP

    with wave.open(str(path), "rb") as handle:
        raw = handle.readframes(HOP * FRAMES)
    samples = torch.frombuffer(bytearray(raw), dtype=torch.int16).float().div(32768)
    need = HOP * FRAMES
    if samples.numel() < need:
        samples = torch.nn.functional.pad(samples, (0, need - samples.numel()))
    return samples[:need]


def _read(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        raw = handle.readframes(handle.getnframes())
    return np.ascontiguousarray(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)


def _write_wav(path: Path, samples) -> None:
    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    pcm = array("h", (int(max(-32768, min(32767, round(float(value) * 32767)))) for value in values))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(pcm.tobytes())


def _correlation(reference, reconstruction) -> float:
    left = np.asarray(reference, dtype=np.float64)
    right = np.asarray(reconstruction, dtype=np.float64)
    left = left - left.mean()
    right = right - right.mean()
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def _mean(items: list[dict]) -> dict:
    def mean(key):
        values = [item[key] for item in items if item[key] is not None]
        return sum(values) / len(values) if values else None
    return {key: mean(key) for key in items[0]} | {"stoi_clips": sum(item["stoi"] is not None for item in items)}


def _peak_rss() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


if __name__ == "__main__":
    raise SystemExit(main())
