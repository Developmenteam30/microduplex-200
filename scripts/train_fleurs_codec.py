"""Train one FLEURS codec candidate.

This script does not open the participant-consent gate and does not read the test
split while choosing a checkpoint.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.fleurs_train import POLICY, precheck, sha256_file  # noqa: E402
from microduplex.project_gate import project_status  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train one FLEURS codec candidate")
    parser.add_argument("--variant", choices=("c1", "c2", "c3"), required=True)
    args = parser.parse_args()
    hold = project_status()
    if hold["training_allowed"] is not False or hold["recruitment_allowed"] is not False:
        print("Refusing to train: participant recruitment or training is open.", file=sys.stderr)
        return 2
    checked = precheck(ROOT)
    if not checked["ok"]:
        print(json.dumps({"precheck_failed": checked["issues"]}))
        return 2
    for row in checked["rows"]["train"]:
        if row["split"] != "train" or "validation" in row["path"].parts or "test" in row["path"].parts:
            print("Refusing to train: training list contains an evaluation file.", file=sys.stderr)
            return 2

    import torch

    from microduplex.codec.gates import evaluate_gates
    from microduplex.codec.model import HOP, build_codec, reconstruction_loss
    from microduplex.codec.size import variant_table

    variant = next(row for row in variant_table() if row["id"] == args.variant)
    torch.manual_seed(POLICY["seed"])
    random.seed(POLICY["seed"])
    model = build_codec(variant)
    device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=POLICY["learning_rate"], betas=POLICY["betas"])
    hindi = [row for row in checked["rows"]["train"] if row["language"] == "hindi"]
    english = [row for row in checked["rows"]["train"] if row["language"] == "english"]
    rng = random.Random(POLICY["seed"])
    log_dir = ROOT / "reports" / "md003b3"
    checkpoint_dir = ROOT / "checkpoints" / "md003b3" / args.variant
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    train_log = log_dir / f"{args.variant}_train.jsonl"
    val_log = log_dir / f"{args.variant}_val.jsonl"
    train_log.write_text("", encoding="utf-8")
    val_log.write_text("", encoding="utf-8")
    best_score = None
    best_path = checkpoint_dir / "best.pt"
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for step in range(1, POLICY["steps"] + 1):
        pool = hindi if step % 2 == 1 else english
        waveform = _window(pool[rng.randrange(len(pool))]["path"], rng, train=True).to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction, penalty = model(waveform)
        loss = reconstruction_loss(prediction, waveform) + penalty
        loss.backward()
        optimizer.step()
        record = {"step": step, "language": "hindi" if step % 2 == 1 else "english", "loss": float(loss.detach())}
        with train_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if step % 50 == 0:
            print(f"{args.variant} step {step} loss {record['loss']:.4f}", flush=True)
        if step % POLICY["validation_every_steps"] == 0 or step == POLICY["steps"]:
            model.eval()
            score, metrics = _evaluate(model, _selection_rows(checked["rows"]["validation"]), reconstruction_loss)
            model.train()
            _append(val_log, {"step": step, "purpose": "selection", **metrics})
            if best_score is None or score < best_score:
                best_score = score
                _save(best_path, model, optimizer, step, args.variant)
                print(f"{args.variant} validation {score:.4f} at step {step}", flush=True)
    last_path = checkpoint_dir / "last.pt"
    _save(last_path, model, optimizer, POLICY["steps"], args.variant)
    _load_model(model, best_path)
    model.eval()
    validation = _evaluate(model, checked["rows"]["validation"], reconstruction_loss)
    heldout = _evaluate(model, checked["rows"]["test"], reconstruction_loss)
    listening = _write_listening(model, checked["rows"]["validation"], args.variant)
    timing = _timing(model, checked["rows"]["validation"][0]["path"])
    causal, streaming = _causality(model, checked["rows"]["validation"][0]["path"])
    export_path = ROOT / "reports" / f"md003b3_{args.variant}.int8.pt"
    export_bytes = _write_int8(model, export_path)
    train_losses = [json.loads(line)["loss"] for line in train_log.read_text().splitlines() if line]
    report = {
        "experiment_id": "MD-003B3",
        "variant": args.variant,
        "training_started": True,
        "codec_frozen": False,
        "dialogue_transformer_trained": False,
        "participant_status": hold["status"],
        "participant_training_allowed": False,
        "dataset": "google/fleurs",
        "revision": checked["revision"],
        "manifests": {
            "train": "datasets/external/fleurs/manifest.jsonl",
            "train_sha256": sha256_file(ROOT / "datasets/external/fleurs/manifest.jsonl"),
            "evaluation": "datasets/external/fleurs/eval_manifest.jsonl",
            "evaluation_sha256": sha256_file(ROOT / "datasets/external/fleurs/eval_manifest.jsonl"),
        },
        "counts": checked["counts"],
        "policy": {key: list(value) if isinstance(value, tuple) else value for key, value in POLICY.items()},
        "seed": POLICY["seed"],
        "started_utc": started,
        "hardware": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "torch": torch.__version__,
            "device": "cpu",
            "note": "Desktop CPU measurement. Not an Android or iOS measurement.",
        },
        "sample_rate": 24000,
        "frame_rate": 12.5,
        "encoder_causal": causal,
        "decoder_streaming": streaming,
        "encoder_params": variant["encoder_params"],
        "decoder_params": variant["decoder_params"],
        "quantizer_params": variant["quantizer_params"],
        "encoder_cap": variant["encoder_cap"],
        "decoder_cap": variant["decoder_cap"],
        "languages_evaluated": ["hindi", "english"],
        "human_listening_passed": False,
        "listening_samples_prepared": listening,
        "content_preserved": None,
        "network_used_at_inference": False,
        "training_loss_decreased": train_losses[-1] < train_losses[0],
        "train_loss_first": train_losses[0],
        "train_loss_last": train_losses[-1],
        "validation_selection_score": best_score,
        "validation_metrics": validation[1],
        "test_metrics": heldout[1],
        "test_used_for_selection": False,
        "objective_metrics_are_listening": False,
        "pesq": {"status": "not_applicable", "reason": "The PESQ reference input is 8 kHz or 16 kHz. These reconstructions are 24 kHz."},
        "stoi": {"status": "not_measured", "proxy": "envelope_correlation", "note": "The envelope correlation is not a STOI score."},
        "timing": timing,
        "exported_checkpoint_bytes": export_bytes,
        "export_path": str(export_path.relative_to(ROOT)),
        "checkpoints": {"best": str(best_path.relative_to(ROOT)), "last": str(last_path.relative_to(ROOT))},
        "logs": {"train": str(train_log.relative_to(ROOT)), "validation": str(val_log.relative_to(ROOT))},
        "hinglish_evaluated": False,
        "full_duplex_evaluated": False,
        "host": "desktop CPU, not a phone",
        "peak_rss_bytes": _peak_rss(),
        "audio_source": "fleurs_accepted_24khz",
    }
    report["gates"] = evaluate_gates(report)
    report_path = ROOT / "reports" / f"md003b3_{args.variant}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(report_path), "validation_selection_score": best_score, "frozen": False}))
    return 0


def _selection_rows(rows: list[dict]) -> list[dict]:
    chosen = []
    for language in ("hindi", "english"):
        pool = sorted((row for row in rows if row["language"] == language), key=lambda row: str(row["path"]))
        chosen.extend(pool[: POLICY["selection_clips_per_language"]])
    return chosen


def _window(path: Path, rng: random.Random, train: bool):
    import torch

    from microduplex.codec.model import HOP

    with wave.open(str(path), "rb") as handle:
        raw = handle.readframes(handle.getnframes())
    samples = torch.frombuffer(bytearray(raw), dtype=torch.int16).float().div(32768)
    need = HOP * POLICY["frames_per_step"]
    if samples.numel() <= need:
        start = 0
        samples = torch.nn.functional.pad(samples, (0, max(0, need - samples.numel())))
    elif train:
        start = rng.randrange(0, samples.numel() - need + 1) // HOP * HOP
    else:
        start = 0
    return samples[start:start + need].view(1, 1, need)


def _evaluate(model, rows: list[dict], reconstruction_loss) -> tuple[float, dict]:
    import torch

    totals = {language: [] for language in ("hindi", "english")}
    for row in rows:
        waveform = _window(row["path"], random.Random(0), train=False)
        with torch.inference_mode():
            prediction, penalty = model(waveform)
            loss = reconstruction_loss(prediction, waveform) + penalty
        target = waveform[..., : prediction.shape[-1]]
        noise = prediction - target
        signal = target.pow(2).sum().clamp(min=1e-12)
        snr = 10 * torch.log10(signal / noise.pow(2).sum().clamp(min=1e-12))
        window = torch.hann_window(1024)
        pred_spec = torch.stft(prediction.squeeze(1), 1024, 256, window=window, return_complex=True).abs()
        true_spec = torch.stft(target.squeeze(1), 1024, 256, window=window, return_complex=True).abs()
        distance = torch.log(pred_spec.clamp(min=1e-5)).sub(torch.log(true_spec.clamp(min=1e-5))).pow(2).mean().sqrt()
        totals[row["language"]].append({
            "reconstruction_loss": float(loss),
            "snr_db": float(snr),
            "log_spectral_distance": float(distance),
            "envelope_correlation": _envelope_correlation(prediction, target),
        })
    summary = {}
    language_losses = []
    for language, clips in totals.items():
        summary[language] = _mean_metrics(clips)
        summary[language]["clips"] = len(clips)
        if clips:
            language_losses.append(summary[language]["reconstruction_loss"])
    summary["combined_unweighted_language_mean"] = _mean_metrics([
        summary[language] for language in ("hindi", "english") if summary[language]["clips"]
    ])
    score = sum(language_losses) / len(language_losses)
    return score, summary


def _mean_metrics(rows: list[dict]) -> dict:
    keys = ("reconstruction_loss", "snr_db", "log_spectral_distance", "envelope_correlation")
    if not rows:
        return {key: None for key in keys} | {"clips": 0}
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}


def _envelope_correlation(prediction, target) -> float:
    import torch

    frame = 480
    usable = min(prediction.shape[-1], target.shape[-1]) // frame * frame
    pred = prediction[..., :usable].reshape(-1, frame).pow(2).mean(-1).sqrt()
    true = target[..., :usable].reshape(-1, frame).pow(2).mean(-1).sqrt()
    pred = pred - pred.mean()
    true = true - true.mean()
    denom = pred.norm() * true.norm()
    if float(denom) == 0:
        return 0.0
    return float((pred * true).sum() / denom)


def _write_listening(model, rows: list[dict], variant: str) -> list[str]:
    import torch

    written = []
    destination = ROOT / "reports" / "md003b3" / "listening" / variant
    destination.mkdir(parents=True, exist_ok=True)
    for language in ("hindi", "english"):
        pool = sorted((row for row in rows if row["language"] == language), key=lambda row: str(row["path"]))
        picks = [pool[0], pool[len(pool) // 2], pool[-1]]
        for index, row in enumerate(picks):
            waveform = _window(row["path"], random.Random(0), train=False)
            with torch.inference_mode():
                prediction, _penalty = model(waveform)
            stem = f"{language}-{index:02d}"
            _write_wav(destination / f"{stem}-source.wav", waveform)
            _write_wav(destination / f"{stem}-reconstruction.wav", prediction)
            written.append(str((destination / f"{stem}-source.wav").relative_to(ROOT)))
    return written


def _write_wav(path: Path, waveform) -> None:
    from array import array

    samples = waveform.detach().reshape(-1).clamp(-1, 1).mul(32767).round()
    pcm = array("h", (int(value) for value in samples.tolist()))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(pcm.tobytes())


def _causality(model, path: Path) -> tuple[bool, bool]:
    import torch

    from microduplex.codec.model import stream_roundtrip

    waveform = _window(path, random.Random(0), train=False)
    with torch.inference_mode():
        base = model.encode_frames(waveform)
        changed = waveform.clone()
        changed[..., -10:] += 5
        shifted = model.encode_frames(changed)
        causal = bool(torch.equal(base[..., :-1], shifted[..., :-1]))
        streamed = stream_roundtrip(model, waveform)
        offline = model.decode_frames(model.encode_frames(waveform))
        length = min(streamed.shape[-1], offline.shape[-1])
        streaming = bool(torch.allclose(streamed[..., :length], offline[..., :length], atol=1e-4, rtol=1e-4))
    return causal, streaming


def _timing(model, path: Path) -> dict:
    import torch

    from microduplex.codec.model import HOP, stream_roundtrip

    waveform = _window(path, random.Random(0), train=False)
    with torch.inference_mode():
        started = time.perf_counter()
        codes = model.encode_frames(waveform)
        encode_seconds = time.perf_counter() - started
        started = time.perf_counter()
        model.decode_frames(codes)
        decode_seconds = time.perf_counter() - started
        started = time.perf_counter()
        stream_roundtrip(model, waveform)
        stream_seconds = time.perf_counter() - started
    samples = waveform.shape[-1]
    return {
        "host": "desktop CPU, not a phone",
        "algorithmic_frame_seconds": HOP / 24000,
        "encode_seconds": encode_seconds,
        "decode_seconds": decode_seconds,
        "stream_seconds": stream_seconds,
        "samples": samples,
        "encode_samples_per_second": samples / encode_seconds,
        "decode_samples_per_second": samples / decode_seconds,
    }


def _save(path: Path, model, optimizer, step: int, variant: str) -> None:
    import torch

    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "seed": POLICY["seed"],
        "variant": variant,
    }, path)


def _load_model(model, path: Path) -> None:
    import torch

    payload = torch.load(path, map_location="cpu")
    model.load_state_dict(payload["model"])


def _append(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _write_int8(model, path: Path) -> int:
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
    return path.stat().st_size


def _peak_rss() -> int:
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


if __name__ == "__main__":
    raise SystemExit(main())
