"""Train C3-D from a read-only copy of the original C3 checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import math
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

from microduplex.c3_guard import ORIGINAL_C3_SHA256, file_sha256, isolation_issues  # noqa: E402
from microduplex.fleurs_train import POLICY, precheck  # noqa: E402

ORIGINAL = ROOT / "checkpoints" / "md003b3" / "c3" / "best.pt"


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the isolated C3-D codebook-recovery run")
    parser.add_argument("--steps", type=int, default=POLICY["steps"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    destination = ROOT / "checkpoints" / "md003c2" / "c3d" / "best.pt"
    issues = isolation_issues(destination, ORIGINAL)
    digest = file_sha256(ORIGINAL) if ORIGINAL.is_file() else ""
    if not digest.startswith("cb18c987") or not digest.endswith("d497") or digest != ORIGINAL_C3_SHA256:
        issues.append("original_c3_hash_not_confirmed")
    if issues:
        print(json.dumps({"refusing": sorted(set(issues))}))
        return 2

    import torch

    from microduplex.codec.codebook_recovery import OBSERVATION_STEPS, DeadCodeRecovery
    from microduplex.codec.model import build_codec
    from microduplex.codec.objectives import stable_spectral_objective
    from microduplex.codec.size import CODEBOOK_SIZE, CODEBOOKS, LATENT, variant_table
    from microduplex.codec_eval import log_spectral_distance, scale_audit, stoi_pair, waveform_l1

    variant = next(row for row in variant_table() if row["id"] == "c3")
    payload = torch.load(ORIGINAL, map_location="cpu")
    torch.manual_seed(POLICY["seed"])
    model = build_codec(variant)
    model.load_state_dict(payload["model"])
    del payload
    if file_sha256(ORIGINAL) != digest:
        print(json.dumps({"refusing": ["original_changed_while_loading"]}))
        return 2
    checked = precheck(ROOT)
    if not checked["ok"]:
        print(json.dumps({"precheck_failed": checked["issues"]}))
        return 2
    hindi = [row for row in checked["rows"]["train"] if row["language"] == "hindi"]
    english = [row for row in checked["rows"]["train"] if row["language"] == "english"]
    validation = checked["rows"]["validation"]
    optimizer = torch.optim.Adam(model.parameters(), lr=POLICY["learning_rate"], betas=POLICY["betas"])
    window = 2 if args.smoke else OBSERVATION_STEPS
    recovery = DeadCodeRecovery(CODEBOOKS, CODEBOOK_SIZE, LATENT, window=window)
    steps = 4 if args.smoke else args.steps
    log_path = ROOT / "reports" / "md003c2" / ("c3d_smoke.jsonl" if args.smoke else "c3d_train.jsonl")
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
    first_unique = None
    last_waveform = None
    model.train()
    for step in range(1, steps + 1):
        language = "hindi" if step % 2 == 1 else "english"
        pool = hindi if language == "hindi" else english
        waveform = _window(pool[rng.randrange(len(pool))]["path"], rng).unsqueeze(0).unsqueeze(0)
        last_waveform = waveform.detach()
        optimizer.zero_grad(set_to_none=True)
        prediction, penalty = model(waveform)
        loss, stats = stable_spectral_objective(prediction, waveform, penalty)
        if not math.isfinite(float(loss.detach())):
            print(json.dumps({"stopped": "non_finite_loss", "step": step}))
            return 2
        loss.backward()
        if not _grads_finite(model):
            print(json.dumps({"stopped": "non_finite_gradient", "step": step}))
            return 2
        unique = _unique_codes(model)
        if first_unique is None:
            first_unique = unique
        recovery.observe(model.quantizer)
        optimizer.step()
        revival = recovery.revive(model.quantizer, optimizer) if recovery.ready() else None
        record = {"step": step, "language": language, "loss": float(loss.detach()), **stats}
        if revival is not None:
            record["revival"] = revival
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if step % 50 == 0 or steps <= 4:
            print(f"c3d step {step} loss {record['loss']:.4f} sc {stats['spectral_convergence']:.4f} silent {stats['silent_frames']}", flush=True)
        if not args.smoke and step % POLICY["validation_every_steps"] == 0:
            score, parts = _selection_score(model, selection_rows)
            print(f"c3d selection {step} {score:.4f} hindi {parts['hindi']:.4f} english {parts['english']:.4f}", flush=True)
            if math.isfinite(score) and score < best_score:
                best_score = score
                best_step = step
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({
        "model": model.state_dict(),
        "step": best_step,
        "seed": POLICY["seed"],
        "experiment": "c3d",
        "selected": best_state is not None,
    }, destination)
    reloaded = torch.load(destination, map_location="cpu")
    probe = build_codec(variant)
    probe.load_state_dict(reloaded["model"])
    del reloaded
    with torch.inference_mode():
        probe(last_waveform)
    after_unique = _unique_codes(probe)
    del probe
    replaced = sum(book["replaced_entries"] for revival in recovery.revivals for book in revival["codebooks"])
    report = {
        "experiment": "c3d",
        "smoke": args.smoke,
        "steps_run": steps,
        "selected_step": best_step,
        "selection_score": None if best_score == float("inf") else best_score,
        "seed": POLICY["seed"],
        "source_sha256": digest,
        "source_unchanged": file_sha256(ORIGINAL) == digest,
        "saved_sha256": file_sha256(destination),
        "checkpoint_reloaded": True,
        "loss_finite": True,
        "gradients_finite": True,
        "unique_codes_first_step": first_unique,
        "unique_codes_after_reload": after_unique,
        "entries_replaced": replaced,
        "revivals": recovery.revivals,
        "peak_rss_bytes": _peak_rss(),
        "caps_changed": False,
        "codec_frozen": False,
        "test_split_used": False,
        "ema": None,
    }
    if args.smoke:
        usage_increased = sum(after_unique) > sum(first_unique or [0])
        report["usage_increased"] = usage_increased
        path = ROOT / "reports" / "md003c2_smoke.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"report": str(path), "usage_increased": usage_increased, "replaced": replaced, "source_unchanged": report["source_unchanged"]}))
        return 0 if usage_increased and replaced > 0 and report["source_unchanged"] else 2
    validation_report, usage = _evaluate(model, validation, stable_spectral_objective, scale_audit, stoi_pair, log_spectral_distance, waveform_l1)
    report["validation"] = validation_report
    report["codebooks"] = usage
    report["streaming"] = _streaming(model, validation)
    report["package_bytes"] = _write_int8(model, ROOT / "reports" / "md003c2_c3d.int8.pt")
    _listening_raw(model, validation, "c3d")
    (ROOT / "reports" / "md003c2_c3d.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    original_payload = torch.load(ORIGINAL, map_location="cpu")
    model.load_state_dict(original_payload["model"])
    del original_payload
    baseline_metrics, baseline_usage = _evaluate(model, validation, stable_spectral_objective, scale_audit, stoi_pair, log_spectral_distance, waveform_l1)
    baseline = {
        "experiment": "c3-baseline",
        "trained_in_this_milestone": False,
        "checkpoint": "checkpoints/md003b3/c3/best.pt",
        "checkpoint_sha256": file_sha256(ORIGINAL),
        "evaluation_configuration": "same validation windows and metrics as C3-D",
        "validation": baseline_metrics,
        "codebooks": baseline_usage,
        "streaming": _streaming(model, validation),
        "package_bytes": _write_int8(model, ROOT / "reports" / "md003c2_c3_baseline.int8.pt"),
        "codec_frozen": False,
        "test_split_used": False,
    }
    _listening_raw(model, validation, "c3")
    (ROOT / "reports" / "md003c2_baseline.json").write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    _blind_listening(validation)
    (ROOT / "reports" / "md003c2_codebook_usage.json").write_text(json.dumps({
        "observation_steps": OBSERVATION_STEPS,
        "inactive_below": 1,
        "quantizer": "residual vector quantization with gradient-updated embeddings",
        "ema": None,
        "training_revivals": recovery.revivals,
        "validation_c3d": usage,
        "validation_baseline": baseline_usage,
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"source_unchanged": file_sha256(ORIGINAL) == digest, "saved": report["saved_sha256"], "rss": report["peak_rss_bytes"]}))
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
                waveform = _fixed_window(row["path"]).unsqueeze(0).unsqueeze(0)
                prediction, penalty = model(waveform)
                loss, _stats = stable_spectral_objective(prediction, waveform, penalty)
                values.append(float(loss))
            parts[language] = sum(values) / len(values)
    model.train()
    return 0.5 * (parts["hindi"] + parts["english"]), parts


def _evaluate(model, rows, objective, scale_audit, stoi_pair, log_spectral_distance, waveform_l1):
    import torch
    from microduplex.codec.model import HOP
    from microduplex.codec.size import CODEBOOK_SIZE

    model.eval()
    totals = {language: [] for language in ("hindi", "english")}
    counts = [Counter() for _ in range(4)]
    with torch.inference_mode():
        for row in rows:
            audio = _read(row["path"])
            frames = min(16, audio.size // HOP)
            if frames < 13:
                continue
            used = audio[: frames * HOP]
            waveform = torch.from_numpy(used).view(1, 1, -1)
            prediction, penalty = model(waveform)
            reconstruction = prediction.squeeze().numpy()
            reference = used[: reconstruction.shape[0]]
            loss, stats = objective(prediction, waveform[..., : reconstruction.shape[0]], penalty)
            audit = scale_audit(reference, reconstruction)
            intelligibility = stoi_pair(reference, reconstruction, 24000)
            totals[row["language"]].append({
                "reconstruction_loss": float(loss),
                "snr_db": audit["reported_snr_db"],
                "stoi": intelligibility["stoi"] if intelligibility["status"] == "valid" else None,
                "estoi": intelligibility["estoi"] if intelligibility["status"] == "valid" else None,
                "spectral_convergence": stats["spectral_convergence"],
                "log_spectral_distance": log_spectral_distance(reference, reconstruction),
                "waveform_l1": waveform_l1(reference, reconstruction),
                "correlation": _correlation(reference, reconstruction),
            })
            indices = model.quantizer.last_indices[0]
            for book in range(4):
                counts[book].update(int(value) for value in indices[book].tolist())
    metrics = {language: _mean(items) | {"clips": len(items)} for language, items in totals.items()}
    books = []
    for book, counter in enumerate(counts):
        total = sum(counter.values()) or 1
        probabilities = [count / total for count in counter.values()]
        entropy = -sum(probability * math.log(probability) for probability in probabilities if probability > 0)
        books.append({
            "codebook": book,
            "active_entries": len(counter),
            "codebook_size": CODEBOOK_SIZE,
            "dead_code_fraction": 1 - len(counter) / CODEBOOK_SIZE,
            "perplexity": math.exp(entropy),
            "assignment_histogram": {str(code): count for code, count in counter.most_common(32)},
        })
    return metrics, books


def _listening_raw(model, rows, label: str) -> None:
    import torch
    from microduplex.codec.model import HOP

    destination = ROOT / "reports" / "md003c2" / "listening" / label
    destination.mkdir(parents=True, exist_ok=True)
    model.eval()
    for language in ("hindi", "english"):
        pool = [row for row in rows if row["language"] == language]
        chosen = (pool[0], pool[len(pool) // 2])
        for index, row in enumerate(chosen):
            audio = _read(row["path"])[: HOP * 16]
            waveform = torch.from_numpy(audio).view(1, 1, -1)
            with torch.inference_mode():
                prediction, _penalty = model(waveform)
            _write_wav(destination / f"{language}-{index:02d}-source.wav", audio[: prediction.shape[-1]])
            _write_wav(destination / f"{language}-{index:02d}-reconstruction.wav", prediction.squeeze().numpy())


def _blind_listening(rows) -> None:
    rng = random.Random(POLICY["seed"])
    manifest = []
    scores = []
    blinded = ROOT / "reports" / "md003c2" / "listening" / "blinded"
    blinded.mkdir(parents=True, exist_ok=True)
    for language in ("hindi", "english"):
        for index in (0, 1):
            sample_id = f"{language}-{index:02d}"
            source = ROOT / "reports" / "md003c2" / "listening" / "c3" / f"{language}-{index:02d}-source.wav"
            reference_name = f"{sample_id}-reference.wav"
            _copy_wav(source, blinded / reference_name)
            manifest.append({"sample_id": sample_id, "language": language, "presentation_label": "reference", "candidate": "reference", "path": str(blinded / reference_name)})
            labels = ["A", "B"]
            rng.shuffle(labels)
            mapping = dict(zip(("c3", "c3d"), labels))
            for candidate, label in mapping.items():
                raw = ROOT / "reports" / "md003c2" / "listening" / candidate / f"{language}-{index:02d}-reconstruction.wav"
                name = f"{sample_id}-{label}.wav"
                _copy_wav(raw, blinded / name)
                manifest.append({"sample_id": sample_id, "language": language, "presentation_label": label, "candidate": candidate, "path": str(blinded / name)})
                scores.append({"sample_id": sample_id, "language": language, "presentation_label": label, "intelligibility": "", "naturalness": "", "artefacts": "", "listener_id": ""})
    _write_csv(ROOT / "reports" / "md003c2_listening_manifest.csv", manifest)
    _write_csv(ROOT / "reports" / "md003c2_listening_scores.csv", scores)


def _streaming(model, rows) -> dict:
    import torch
    from microduplex.codec.model import HOP, stream_roundtrip

    model.eval()
    audio = None
    for row in rows:
        candidate = _read(row["path"])
        if candidate.size >= HOP * 16:
            audio = candidate[: HOP * 16]
            break
    waveform = torch.from_numpy(audio).view(1, 1, -1)
    with torch.inference_mode():
        model.encode_frames(waveform)
        started = time.perf_counter()
        indices = model.encode_frames(waveform)
        encode_seconds = time.perf_counter() - started
        started = time.perf_counter()
        offline = model.decode_frames(indices)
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


def _write_int8(model, path: Path) -> int:
    import torch

    payload = {}
    for name, tensor in model.state_dict().items():
        if tensor.dtype.is_floating_point:
            scale = tensor.detach().abs().max().clamp(min=1e-8) / 127
            payload[name] = {"values": torch.clamp(torch.round(tensor.detach() / scale), -127, 127).to(torch.int8).cpu(), "scale": scale.cpu()}
        else:
            payload[name] = tensor.detach().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path.stat().st_size


def _unique_codes(model) -> list[int]:
    indices = model.quantizer.last_indices[0]
    return [len(set(int(value) for value in indices[book].tolist())) for book in range(indices.shape[0])]


def _grads_finite(model) -> bool:
    import torch

    for parameter in model.parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            return False
    return True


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


def _window(path: Path, rng: random.Random):
    import torch
    from microduplex.codec.model import HOP

    with wave.open(str(path), "rb") as handle:
        raw = handle.readframes(handle.getnframes())
    samples = torch.frombuffer(bytearray(raw), dtype=torch.int16).float().div(32768)
    need = HOP * POLICY["frames_per_step"]
    if samples.numel() <= need:
        samples = torch.nn.functional.pad(samples, (0, max(0, need - samples.numel())))
        start = 0
    else:
        start = rng.randrange(0, samples.numel() - need + 1) // HOP * HOP
    return samples[start:start + need]


def _fixed_window(path: Path):
    import torch
    from microduplex.codec.model import HOP

    with wave.open(str(path), "rb") as handle:
        raw = handle.readframes(HOP * POLICY["frames_per_step"])
    samples = torch.frombuffer(bytearray(raw), dtype=torch.int16).float().div(32768)
    need = HOP * POLICY["frames_per_step"]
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


def _copy_wav(source: Path, destination: Path) -> None:
    destination.write_bytes(source.read_bytes())


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _peak_rss() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


if __name__ == "__main__":
    raise SystemExit(main())
