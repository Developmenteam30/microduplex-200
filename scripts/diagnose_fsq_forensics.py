"""Read-only forensic checks for the selected FSQ checkpoint.

No optimizer step, no checkpoint write, and no test-split audio.
"""

from __future__ import annotations

import json
import math
import sys
import wave
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.c3_guard import file_sha256  # noqa: E402
from microduplex.codec.fsq import HOP, LEVELS, SAMPLE_RATE, FSQCodec, architecture_summary  # noqa: E402
from microduplex.codec.objectives import stable_spectral_convergence  # noqa: E402
from microduplex.codec_eval import scale_audit, stoi_pair, waveform_l1  # noqa: E402
from microduplex.fleurs_train import precheck  # noqa: E402
from microduplex.fsq_guard import C3_SHA256, C3D_SHA256  # noqa: E402

FSQ_PATH = ROOT / "checkpoints" / "md003d1" / "fsq" / "best.pt"
FSQ_SHA256 = "7767a299b9ec5173362b25c14f5af013bab9485bda8123fdbdb818884921254d"
C3_PATH = ROOT / "checkpoints" / "md003b3" / "c3" / "best.pt"
C3D_PATH = ROOT / "checkpoints" / "md003c2" / "c3d" / "best.pt"
FRAMES = 64


def main() -> int:
    before = _hashes()
    if before["fsq"] != FSQ_SHA256 or before["c3"] != C3_SHA256 or before["c3d"] != C3D_SHA256:
        print(json.dumps({"refusing": "hash mismatch", "hashes": before}))
        return 2
    checked = precheck(ROOT)
    if not checked["ok"]:
        print(json.dumps({"precheck_failed": checked["issues"]}))
        return 2
    validation = [row for row in checked["rows"]["validation"] if row["language"] in ("hindi", "english")]
    payload = torch.load(FSQ_PATH, map_location="cpu")
    model = FSQCodec()
    model.load_state_dict(payload["model"])
    integrity = _integrity(payload, model, validation[0]["path"])
    del payload
    model.eval()
    utilization = _utilization(model, validation)
    pipeline = _pipeline(model, validation)
    gradients = _gradients(model, validation)
    controls = _controls(model, validation)
    metrics = _metrics(model, validation)
    if _hashes() != before:
        print(json.dumps({"refusing": "a protected file changed"}))
        return 2
    common = {
        "training_performed": False,
        "optimizer_step_applied": False,
        "test_split_used": False,
        "hashes_unchanged": True,
        "hashes": before,
    }
    _write("md003d2_channel_utilization.json", {**common, **utilization})
    _write("md003d2_reconstruction_diagnostics.json", {**common, "integrity": integrity, "pipeline": pipeline, "controls": controls, "gradients": gradients})
    _write("md003d2_fsq_forensics.json", {**common, "integrity": integrity, "validation": metrics, "controls_summary": controls["summary"], "gradient_summary": gradients["summary"], "utilization_summary": utilization["summary"]})
    print(json.dumps({"wrote": "md003d2", "hashes_unchanged": True}))
    return 0


def _integrity(payload: dict, model: FSQCodec, sample: Path) -> dict:
    fresh = FSQCodec()
    missing, unexpected = fresh.load_state_dict(model.state_dict(), strict=False)
    with wave.open(str(sample), "rb") as handle:
        header = {"rate": handle.getframerate(), "channels": handle.getnchannels(), "width_bytes": handle.getsampwidth()}
    return {
        "checkpoint_step": payload.get("step"),
        "checkpoint_seed": payload.get("seed"),
        "checkpoint_experiment": payload.get("experiment"),
        "configuration_matches_code": architecture_summary()["levels"] == list(LEVELS) and payload.get("step") == 300,
        "state_dict_matches_current_module": missing == [] and unexpected == [],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "quantizer_parameters": sum(parameter.numel() for parameter in model.quantizer.parameters()),
        "sample_header": header,
        "normalization": "int16 / 32768, no mu-law or other companding",
        "comparison": "decoder tanh output is compared with the same float waveform, trimmed to an integer number of hops",
        "weights_finite": all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters()),
    }


def _utilization(model, rows: list[dict]) -> dict:
    per_language = {language: [Counter() for _ in LEVELS] for language in ("hindi", "english")}
    quartiles = [[Counter() for _ in range(4)] for _ in LEVELS]
    encoder_abs = [[] for _ in LEVELS]
    with torch.inference_mode():
        for row in rows:
            audio = _read(row["path"])
            frames = min(FRAMES, audio.size // HOP)
            if frames < 4:
                continue
            waveform = torch.from_numpy(audio[: frames * HOP]).view(1, 1, -1)
            _prediction, codes = model(waveform)
            latent = model.last_latent[0]
            codes = codes[0]
            for dimension, level in enumerate(LEVELS):
                values = [int(value) for value in codes[dimension].tolist()]
                per_language[row["language"]][dimension].update(values)
                encoder_abs[dimension].extend(float(value) for value in latent[dimension].abs().tolist())
                edges = [0, frames // 4, frames // 2, 3 * frames // 4, frames]
                for quartile in range(4):
                    quartiles[dimension][quartile].update(values[edges[quartile]:edges[quartile + 1]])
    dimensions = []
    for dimension, level in enumerate(LEVELS):
        combined = Counter()
        for language in ("hindi", "english"):
            combined.update(per_language[language][dimension])
        center = level // 2
        dimensions.append({
            "dimension": dimension,
            "levels": level,
            "center_bin": center,
            "center_bin_percentage": _share(combined, center),
            "entropy_nats": _entropy(combined),
            "perplexity": math.exp(_entropy(combined)) if combined else 0.0,
            "occupancy": {str(code): count for code, count in sorted(combined.items())},
            "by_language": {
                language: {
                    "center_bin_percentage": _share(per_language[language][dimension], center),
                    "perplexity": math.exp(_entropy(per_language[language][dimension])) if per_language[language][dimension] else 0.0,
                    "occupancy": {str(code): count for code, count in sorted(per_language[language][dimension].items())},
                }
                for language in ("hindi", "english")
            },
            "center_bin_percentage_by_time_quartile": [_share(quartiles[dimension][quartile], center) for quartile in range(4)],
            "encoder_abs_mean": sum(encoder_abs[dimension]) / len(encoder_abs[dimension]),
            "encoder_abs_max": max(encoder_abs[dimension]),
            "fraction_of_frames_outside_center_bin": 1.0 - _share(combined, center),
        })
    inactive = sum(item["center_bin_percentage"] > 0.99 for item in dimensions)
    return {
        "summary": {
            "channels": len(dimensions),
            "channels_over_99_percent_center": inactive,
            "mean_center_bin_percentage": sum(item["center_bin_percentage"] for item in dimensions) / len(dimensions),
        },
        "dimensions": dimensions,
    }


def _pipeline(model, rows: list[dict]) -> dict:
    traces = {}
    with torch.inference_mode():
        for language in ("hindi", "english"):
            row = next(item for item in rows if item["language"] == language)
            audio = _read(row["path"])
            frames = min(FRAMES, audio.size // HOP)
            waveform = torch.from_numpy(audio[: frames * HOP]).view(1, 1, -1)
            latent = model.encoder(waveform)[..., :frames]
            quantized, codes = model.quantizer(latent)
            dequantized = model.quantizer.dequantize(codes)
            output = model.decoder(quantized)[..., : frames * HOP]
            traces[language] = {
                "frames": frames,
                "length_match": int(output.shape[-1]) == int(waveform.shape[-1]),
                "dequantized_matches_quantized": bool(torch.allclose(quantized, dequantized)),
                "input_waveform": _stats(waveform),
                "encoder_output": _stats(latent),
                "quantized_representation": _stats(quantized),
                "dequantized_representation": _stats(dequantized),
                "decoder_input": _stats(quantized),
                "decoder_output": _stats(output),
            }
    return traces


def _gradients(model, rows: list[dict]) -> dict:
    model.train()
    records = []
    for language in ("hindi", "english"):
        row = next(item for item in rows if item["language"] == language)
        waveform = torch.from_numpy(_read(row["path"])[: HOP * 16]).view(1, 1, -1)
        records.append({"language": language, **_one_gradient(model, waveform)})
    model.zero_grad(set_to_none=True)
    model.eval()
    return {"optimizer_step_applied": False, "records": records, "summary": _gradient_summary(records)}


def _one_gradient(model, waveform: torch.Tensor) -> dict:
    prediction, _codes = model(waveform)
    target = waveform[..., : prediction.shape[-1]]
    wave = F.l1_loss(prediction, target)
    log_magnitude, convergence = _spectral_parts(prediction, target)
    total = wave + (log_magnitude + convergence) / 3
    parts = {}
    for name, term in (("waveform_l1", wave), ("log_magnitude", log_magnitude), ("spectral_convergence", convergence), ("total", total)):
        model.zero_grad(set_to_none=True)
        term.backward(retain_graph=True)
        parts[name] = {"value": float(term.detach()), **_grad_groups(model)}
    model.zero_grad(set_to_none=True)
    return parts


def _spectral_parts(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    log_magnitude = prediction.new_zeros(())
    convergence = prediction.new_zeros(())
    for n_fft, hop in ((512, 128), (1024, 256), (2048, 512)):
        window = torch.hann_window(n_fft)
        pred_spec = torch.stft(prediction.squeeze(1), n_fft, hop, window=window, return_complex=True).abs()
        true_spec = torch.stft(target.squeeze(1), n_fft, hop, window=window, return_complex=True).abs()
        log_magnitude = log_magnitude + F.l1_loss(torch.log(pred_spec.clamp(min=1e-5)), torch.log(true_spec.clamp(min=1e-5)))
        term, _silent, _active = stable_spectral_convergence(true_spec, pred_spec)
        convergence = convergence + term
    return log_magnitude, convergence


def _controls(model, rows: list[dict]) -> dict:
    buckets = {language: {"continuous": [], "fsq": [], "perturbed": []} for language in ("hindi", "english")}
    examples = {}
    with torch.inference_mode():
        for row in rows:
            audio = _read(row["path"])
            frames = min(FRAMES, audio.size // HOP)
            if frames * HOP < 24000:
                continue
            waveform = torch.from_numpy(audio[: frames * HOP]).view(1, 1, -1)
            latent = model.encoder(waveform)[..., :frames]
            continuous = model.decoder(torch.tanh(latent))[..., : waveform.shape[-1]]
            quantized, _codes = model.quantizer(latent)
            fsq_audio = model.decoder(quantized)[..., : waveform.shape[-1]]
            perturbed = model.decoder(quantized + _shift(quantized))[..., : waveform.shape[-1]]
            reference = waveform[0, 0]
            language = row["language"]
            buckets[language]["continuous"].append(_pair(reference, continuous[0, 0]))
            buckets[language]["fsq"].append(_pair(reference, fsq_audio[0, 0]))
            buckets[language]["perturbed"].append(_pair(reference, perturbed[0, 0]))
        for language in ("hindi", "english"):
            row = next(item for item in rows if item["language"] == language)
            audio = _read(row["path"])[: HOP * FRAMES]
            waveform = torch.from_numpy(audio).view(1, 1, -1)
            latent = model.encoder(waveform)[..., : audio.size // HOP]
            quantized, _codes = model.quantizer(latent)
            continuous = model.decoder(torch.tanh(latent))
            fsq_audio = model.decoder(quantized)
            moved = model.decoder(quantized + _shift(quantized))
            examples[language] = {
                "continuous_vs_fsq_max_abs": float((continuous - fsq_audio).abs().max()),
                "perturbation_changes_output_max_abs": float((fsq_audio - moved).abs().max()),
            }
    return {
        "continuous_input": "tanh(encoder output), rounding removed",
        "perturbation": "add 0.5 to FSQ channel 0",
        "summary": {language: {mode: _average(items) for mode, items in modes.items()} for language, modes in buckets.items()},
        "fixed_batches": examples,
    }


def _metrics(model, rows: list[dict]) -> dict:
    totals = {language: [] for language in ("hindi", "english")}
    with torch.inference_mode():
        for row in rows:
            audio = _read(row["path"])
            frames = min(FRAMES, audio.size // HOP)
            if frames * HOP < 24000:
                continue
            used = audio[: frames * HOP]
            waveform = torch.from_numpy(used).view(1, 1, -1)
            prediction, _codes = model(waveform)
            reconstruction = prediction.squeeze().numpy()
            reference = used[: reconstruction.shape[0]]
            audit = scale_audit(reference, reconstruction)
            intelligibility = stoi_pair(reference, reconstruction, SAMPLE_RATE)
            window = torch.hann_window(1024)
            true_spec = torch.stft(torch.from_numpy(reference), 1024, 256, window=window, return_complex=True).abs()
            pred_spec = torch.stft(torch.from_numpy(np.ascontiguousarray(reconstruction)), 1024, 256, window=window, return_complex=True).abs()
            convergence, _silent, _active = stable_spectral_convergence(true_spec, pred_spec)
            reference_rms = _rms(reference)
            reconstruction_rms = _rms(reconstruction)
            totals[row["language"]].append({
                "snr_db": audit["reported_snr_db"],
                "stoi": intelligibility["stoi"] if intelligibility["status"] == "valid" else None,
                "estoi": intelligibility["estoi"] if intelligibility["status"] == "valid" else None,
                "correlation": _correlation(reference, reconstruction),
                "waveform_l1": waveform_l1(reference, reconstruction),
                "spectral_convergence": float(convergence),
                "rms_ratio": reconstruction_rms / reference_rms if reference_rms else None,
                "length_match": len(reference) == len(reconstruction),
            })
    return {
        language: _average(items) | {"clips": len(items), "length_mismatches": sum(not item["length_match"] for item in items)}
        for language, items in totals.items()
    }


def _shift(quantized: torch.Tensor) -> torch.Tensor:
    shift = torch.zeros_like(quantized)
    shift[:, 0] = 0.5
    return shift


def _pair(reference: torch.Tensor, reconstruction: torch.Tensor) -> dict:
    left = reference.detach().cpu().numpy()
    right = reconstruction.detach().cpu().numpy()
    return {"correlation": _correlation(left, right), "waveform_l1": waveform_l1(left, right), "rms_ratio": _rms(right) / _rms(left) if _rms(left) else None}


def _grad_groups(model) -> dict:
    def norm(module):
        total = 0.0
        active = 0
        count = 0
        for parameter in module.parameters():
            count += parameter.numel()
            if parameter.grad is not None:
                total += float(parameter.grad.detach().pow(2).sum())
                active += int((parameter.grad.detach() != 0).sum())
        return {"grad_norm": math.sqrt(total), "parameters": count, "nonzero_gradient_values": active}

    finite = all(bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters() if parameter.grad is not None)
    return {"encoder": norm(model.encoder), "decoder": norm(model.decoder), "finite": finite}


def _gradient_summary(records: list[dict]) -> dict:
    contributions = {}
    for name in ("waveform_l1", "log_magnitude", "spectral_convergence"):
        contributions[name] = sum(record[name]["value"] for record in records) / len(records)
    return {
        "mean_component_values": contributions,
        "log_magnitude_share_of_unweighted_components": contributions["log_magnitude"] / sum(contributions.values()),
        "encoder_grad_norm_from_total": sum(record["total"]["encoder"]["grad_norm"] for record in records) / len(records),
        "decoder_grad_norm_from_total": sum(record["total"]["decoder"]["grad_norm"] for record in records) / len(records),
        "encoder_grad_norm_from_waveform": sum(record["waveform_l1"]["encoder"]["grad_norm"] for record in records) / len(records),
        "encoder_grad_norm_from_log_magnitude": sum(record["log_magnitude"]["encoder"]["grad_norm"] for record in records) / len(records),
        "encoder_grad_norm_from_spectral_convergence": sum(record["spectral_convergence"]["encoder"]["grad_norm"] for record in records) / len(records),
        "decoder_grad_norm_from_waveform": sum(record["waveform_l1"]["decoder"]["grad_norm"] for record in records) / len(records),
        "decoder_grad_norm_from_log_magnitude": sum(record["log_magnitude"]["decoder"]["grad_norm"] for record in records) / len(records),
    }


def _stats(tensor: torch.Tensor) -> dict:
    finite = tensor[torch.isfinite(tensor)]
    return {
        "mean": float(finite.mean()) if finite.numel() else None,
        "std": float(finite.std()) if finite.numel() > 1 else 0.0,
        "rms": float(finite.pow(2).mean().sqrt()) if finite.numel() else None,
        "peak": float(finite.abs().max()) if finite.numel() else None,
        "min": float(finite.min()) if finite.numel() else None,
        "max": float(finite.max()) if finite.numel() else None,
        "nan": int(torch.isnan(tensor).sum()),
        "inf": int(torch.isinf(tensor).sum()),
    }


def _share(counter: Counter, code: int) -> float:
    total = sum(counter.values())
    if total == 0:
        return 0.0
    return counter.get(code, 0) / total


def _entropy(counter: Counter) -> float:
    total = sum(counter.values())
    if total == 0:
        return 0.0
    return -sum((count / total) * math.log(count / total) for count in counter.values() if count)


def _average(items: list[dict]) -> dict:
    if not items:
        return {}
    result = {}
    for key in items[0]:
        values = [item[key] for item in items if item[key] is not None and not isinstance(item[key], bool)]
        result[key] = sum(values) / len(values) if values else None
    return result


def _correlation(reference, reconstruction) -> float:
    left = np.asarray(reference, dtype=np.float64)
    right = np.asarray(reconstruction, dtype=np.float64)
    left = left - left.mean()
    right = right - right.mean()
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def _rms(values) -> float:
    array = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(array * array))) if array.size else 0.0


def _read(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        if handle.getframerate() != SAMPLE_RATE or handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise RuntimeError(f"unexpected wav format: {path}")
        raw = handle.readframes(handle.getnframes())
    return np.ascontiguousarray(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)


def _hashes() -> dict:
    return {
        "fsq": file_sha256(FSQ_PATH),
        "c3": file_sha256(C3_PATH),
        "c3d": file_sha256(C3D_PATH),
        "train_manifest": file_sha256(ROOT / "datasets" / "external" / "fleurs" / "manifest.jsonl"),
        "eval_manifest": file_sha256(ROOT / "datasets" / "external" / "fleurs" / "eval_manifest.jsonl"),
    }


def _write(name: str, payload: dict) -> None:
    (ROOT / "reports" / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
