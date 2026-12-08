"""Train a C3-derived intelligibility experiment without touching the original checkpoint."""

from __future__ import annotations

import argparse
import json
import random
import resource
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.c3_guard import file_sha256, isolation_issues  # noqa: E402
from microduplex.fleurs_train import POLICY, precheck  # noqa: E402

ORIGINAL = ROOT / "checkpoints" / "md003b3" / "c3" / "best.pt"
EXPERIMENTS = {
    "a": {"objective": "baseline", "balanced": False},
    "b": {"objective": "spectral", "balanced": False},
    "c": {"objective": "spectral", "balanced": True},
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train one isolated C3 intelligibility experiment")
    parser.add_argument("--experiment", choices=tuple(EXPERIMENTS), required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    spec = EXPERIMENTS[args.experiment]
    destination_dir = ROOT / "checkpoints" / "md003c1" / f"c3{args.experiment}"
    destination = destination_dir / "best.pt"
    issues = isolation_issues(destination, ORIGINAL)
    if issues:
        print(json.dumps({"refusing": issues}))
        return 2
    before = file_sha256(ORIGINAL)

    import torch

    from microduplex.codec.model import HOP, build_codec
    from microduplex.codec.objectives import baseline_objective, spectral_objective
    from microduplex.codec.size import variant_table
    from microduplex.codec_eval import log_spectral_distance, scale_audit, spectral_convergence, stoi_pair, waveform_l1

    variant = next(row for row in variant_table() if row["id"] == "c3")
    payload = torch.load(ORIGINAL, map_location="cpu")
    torch.manual_seed(POLICY["seed"])
    model = build_codec(variant)
    model.load_state_dict(payload["model"])
    del payload
    if file_sha256(ORIGINAL) != before:
        print(json.dumps({"refusing": ["original_changed_while_loading"]}))
        return 2
    objective = baseline_objective if spec["objective"] == "baseline" else spectral_objective
    optimizer = torch.optim.Adam(model.parameters(), lr=POLICY["learning_rate"], betas=POLICY["betas"])
    checked = precheck(ROOT)
    if not checked["ok"]:
        print(json.dumps({"precheck_failed": checked["issues"]}))
        return 2
    hindi = [row for row in checked["rows"]["train"] if row["language"] == "hindi"]
    english = [row for row in checked["rows"]["train"] if row["language"] == "english"]
    rng = random.Random(POLICY["seed"])
    steps = 2 if args.smoke else args.steps
    log_path = ROOT / "reports" / "md003c1" / f"c3{args.experiment}_train.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    destination_dir.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")
    val_rows = checked["rows"]["validation"]
    selection_rows = {
        language: sorted((row for row in val_rows if row["language"] == language), key=lambda row: str(row["path"]))[:8]
        for language in ("hindi", "english")
    }
    best_score = float("inf")
    best_state = None
    best_step = steps
    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        if spec["balanced"]:
            losses = {}
            for language, pool in (("hindi", hindi), ("english", english)):
                waveform = _window(pool[rng.randrange(len(pool))]["path"], rng).unsqueeze(0).unsqueeze(0)
                prediction, penalty = model(waveform)
                losses[language] = objective(prediction, waveform, penalty)
                (0.5 * losses[language]).backward()
            record = {
                "step": step,
                "loss": float(0.5 * (losses["hindi"].detach() + losses["english"].detach())),
                "hindi": float(losses["hindi"].detach()),
                "english": float(losses["english"].detach()),
            }
        else:
            language = "hindi" if step % 2 == 1 else "english"
            pool = hindi if language == "hindi" else english
            waveform = _window(pool[rng.randrange(len(pool))]["path"], rng).unsqueeze(0).unsqueeze(0)
            prediction, penalty = model(waveform)
            loss = objective(prediction, waveform, penalty)
            loss.backward()
            record = {"step": step, "language": language, "loss": float(loss.detach())}
        optimizer.step()
        if step % 50 == 0 or steps <= 2:
            print(f"c3{args.experiment} step {step} loss {record['loss']:.4f}", flush=True)
        if not args.smoke and step % 100 == 0:
            score, parts = _selection_score(model, objective, selection_rows)
            record["selection_score"] = score
            record["selection_hindi"] = parts["hindi"]
            record["selection_english"] = parts["english"]
            print(f"c3{args.experiment} selection {step} {score:.4f} hindi {parts['hindi']:.4f} english {parts['english']:.4f}", flush=True)
            if score < best_score:
                best_score = score
                best_step = step
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    last_path = destination_dir / "last.pt"
    torch.save({"model": model.state_dict(), "step": steps, "seed": POLICY["seed"], "experiment": args.experiment, "objective": spec, "selected": False}, last_path)
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({
        "model": model.state_dict(),
        "step": best_step,
        "seed": POLICY["seed"],
        "experiment": args.experiment,
        "objective": spec,
        "selection_score": None if best_score == float("inf") else best_score,
        "selected": best_state is not None,
    }, destination)
    after = file_sha256(ORIGINAL)
    report = {
        "experiment": f"c3{args.experiment}",
        "smoke": args.smoke,
        "steps": steps,
        "objective": spec,
        "seed": POLICY["seed"],
        "source_checkpoint": str(ORIGINAL.relative_to(ROOT)),
        "source_sha256": before,
        "source_unchanged": after == before,
        "saved_checkpoint": str(destination.relative_to(ROOT)),
        "saved_sha256": file_sha256(destination),
        "selected_step": best_step,
        "selection_score": None if best_score == float("inf") else best_score,
        "selection_uses": "validation objective on 8 Hindi and 8 English clips; final comparison uses STOI",
        "test_split_used": False,
        "original_overwritten": False,
        "codec_frozen": False,
        "peak_rss_bytes": _peak_rss(),
        "caps_changed": False,
    }
    if not args.smoke:
        report["validation"] = _evaluate(model, checked["rows"]["validation"], stoi_pair, scale_audit, log_spectral_distance, spectral_convergence, waveform_l1)
        report["codebooks"] = _codebooks(model, checked["rows"]["validation"])
        report["streaming"] = _streaming(model, checked["rows"]["validation"])
        report["package_bytes"] = _write_int8(model, ROOT / "reports" / f"md003c1_c3{args.experiment}.int8.pt")
        _listening(model, checked["rows"]["validation"], args.experiment)
        report["human_listening_scored"] = False
    report_path = ROOT / "reports" / ("md003c1_smoke.json" if args.smoke else f"md003c1_experiment_{args.experiment}.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "source_unchanged": report["source_unchanged"], "rss": report["peak_rss_bytes"]}))
    return 0


def _selection_score(model, objective, rows: dict) -> tuple[float, dict]:
    import torch
    model.eval()
    parts = {}
    with torch.inference_mode():
        for language, pool in rows.items():
            values = []
            for row in pool:
                waveform = _fixed_window(row["path"]).unsqueeze(0).unsqueeze(0)
                prediction, penalty = model(waveform)
                values.append(float(objective(prediction, waveform, penalty)))
            parts[language] = sum(values) / len(values)
    model.train()
    return 0.5 * (parts["hindi"] + parts["english"]), parts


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


def _evaluate(model, rows: list[dict], stoi_pair, scale_audit, log_spectral_distance, spectral_convergence, waveform_l1) -> dict:
    import torch
    from microduplex.codec.model import HOP
    model.eval()
    totals = {language: [] for language in ("hindi", "english")}
    with torch.inference_mode():
        for row in rows:
            audio = _read(row["path"])
            frames = min(16, audio.size // HOP)
            if frames < 13:
                continue
            used = audio[: frames * HOP]
            waveform = torch.from_numpy(used).view(1, 1, -1)
            prediction, _penalty = model(waveform)
            reconstruction = prediction.squeeze().numpy()
            reference = used[: reconstruction.shape[0]]
            audit = scale_audit(reference, reconstruction)
            intelligibility = stoi_pair(reference, reconstruction, 24000)
            totals[row["language"]].append({
                "snr_db": audit["reported_snr_db"],
                "stoi": intelligibility["stoi"] if intelligibility["status"] == "valid" else None,
                "estoi": intelligibility["estoi"] if intelligibility["status"] == "valid" else None,
                "log_spectral_distance": log_spectral_distance(reference, reconstruction),
                "spectral_convergence": spectral_convergence(reference, reconstruction),
                "waveform_l1": waveform_l1(reference, reconstruction),
            })
    return {language: _mean_metrics(items) | {"clips": len(items)} for language, items in totals.items()}


def _codebooks(model, rows: list[dict]) -> list[dict]:
    import math
    import torch
    from collections import Counter
    from microduplex.codec.model import HOP
    from microduplex.codec.size import CODEBOOK_SIZE
    counts = [Counter() for _ in range(4)]
    model.eval()
    with torch.inference_mode():
        for row in rows[:32]:
            audio = _read(row["path"])[: HOP * 4]
            waveform = torch.from_numpy(audio).view(1, 1, -1)
            latent = model.encoder(waveform)[..., :4]
            _straight, indices, _loss = model.quantizer(latent)
            for book in range(4):
                counts[book].update(int(value) for value in indices[0, book].tolist())
    books = []
    for book, counter in enumerate(counts):
        total = sum(counter.values()) or 1
        probabilities = [count / total for count in counter.values()]
        entropy = -sum(prob * math.log(prob) for prob in probabilities if prob > 0)
        books.append({
            "codebook": book,
            "used_codes": len(counter),
            "dead_code_fraction": 1 - len(counter) / CODEBOOK_SIZE,
            "perplexity": math.exp(entropy),
        })
    return books


def _streaming(model, rows: list[dict]) -> dict:
    import torch
    from microduplex.codec.model import HOP, stream_roundtrip
    model.eval()
    audio = None
    for row in rows:
        candidate = _read(row["path"])
        if candidate.size >= HOP * 16:
            audio = candidate[: HOP * 16]
            break
    if audio is None:
        return {"status": "not_measured"}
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
    difference = float((offline - streamed).abs().max())
    return {
        "samples": int(audio.size),
        "encode_seconds": encode_seconds,
        "decode_seconds": decode_seconds,
        "offline_vs_streaming_max_abs": difference,
        "host": "desktop CPU, not a phone",
        "full_duplex": False,
    }


def _listening(model, rows: list[dict], experiment: str) -> None:
    import torch
    from microduplex.codec.model import HOP
    destination = ROOT / "reports" / "md003c1" / "listening" / f"c3{experiment}"
    destination.mkdir(parents=True, exist_ok=True)
    model.eval()
    for language in ("hindi", "english"):
        pool = [row for row in rows if row["language"] == language]
        for index, row in enumerate((pool[0], pool[len(pool) // 2])):
            audio = _read(row["path"])[: HOP * 16]
            waveform = torch.from_numpy(audio).view(1, 1, -1)
            with torch.inference_mode():
                prediction, _penalty = model(waveform)
            _write_wav(destination / f"{language}-{index:02d}-source.wav", audio[: prediction.shape[-1]])
            _write_wav(destination / f"{language}-{index:02d}-reconstruction.wav", prediction.squeeze().numpy())


def _write_wav(path: Path, samples) -> None:
    from array import array
    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    pcm = array("h", (int(max(-32768, min(32767, round(float(value) * 32767)))) for value in values))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(pcm.tobytes())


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


def _read(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        raw = handle.readframes(handle.getnframes())
    return np.ascontiguousarray(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)


def _mean_metrics(items: list[dict]) -> dict:
    def mean(key):
        values = [item[key] for item in items if item[key] is not None]
        return sum(values) / len(values) if values else None
    return {
        "snr_db": mean("snr_db"),
        "stoi": mean("stoi"),
        "estoi": mean("estoi"),
        "log_spectral_distance": mean("log_spectral_distance"),
        "spectral_convergence": mean("spectral_convergence"),
        "waveform_l1": mean("waveform_l1"),
        "stoi_clips": sum(item["stoi"] is not None for item in items),
    }


def _peak_rss() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


if __name__ == "__main__":
    raise SystemExit(main())
