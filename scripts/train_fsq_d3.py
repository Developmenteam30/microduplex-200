"""FSQ-D3 reconstruction-objective experiment.

Reads the step-300 FSQ checkpoint and writes only under checkpoints/md003d3.
The training path is decoder(tanh(encoder(x))), with rounding removed.
"""

from __future__ import annotations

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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.c3_guard import file_sha256  # noqa: E402
from microduplex.codec.fsq import HOP, LEVELS, SAMPLE_RATE, FSQCodec, architecture_summary, stream_roundtrip  # noqa: E402
from microduplex.codec.objectives import (  # noqa: E402
    COMPONENT_NAMES,
    balanced_reconstruction_objective,
    reconstruction_balance_weights,
    reconstruction_components,
)
from microduplex.codec_eval import scale_audit, stoi_pair, waveform_l1  # noqa: E402
from microduplex.fleurs_train import POLICY, precheck  # noqa: E402
from microduplex.fsq_guard import C3_SHA256, C3D_SHA256, FSQ_D1_SHA256, d3_destination_issues  # noqa: E402

FSQ_PATH = ROOT / "checkpoints" / "md003d1" / "fsq" / "best.pt"
C3_PATH = ROOT / "checkpoints" / "md003b3" / "c3" / "best.pt"
C3D_PATH = ROOT / "checkpoints" / "md003c2" / "c3d" / "best.pt"
DESTINATION = ROOT / "checkpoints" / "md003d3" / "fsq"
TRAIN_MANIFEST_SHA256 = "dbcb3f271f021870c8622e99a0a4b0c4c6680f97012634fd05ab32618831dca2"
EVAL_MANIFEST_SHA256 = "6b1246bd3f69b972f637eda803bc7fba30fc55a768e034267afff59271e75486"
SMOKE_STEPS = 100
FULL_STEPS = 500
TRAIN_FRAMES = 16
EVAL_FRAMES = 64
PACKAGE_LIMIT_BYTES = 200_000_000


def main() -> int:
    before = _hashes()
    issues = _protection_issues(before)
    if issues:
        print(json.dumps({"refusing": issues, "hashes": before}))
        return 2
    checked = precheck(ROOT)
    if not checked["ok"]:
        print(json.dumps({"precheck_failed": checked["issues"]}))
        return 2
    if d3_destination_issues(DESTINATION / "best.pt"):
        print(json.dumps({"refusing": d3_destination_issues(DESTINATION / "best.pt")}))
        return 2
    validation = [row for row in checked["rows"]["validation"] if row["language"] in ("hindi", "english")]
    train_rows = [row for row in checked["rows"]["train"] if row["language"] in ("hindi", "english")]
    payload = torch.load(FSQ_PATH, map_location="cpu")
    if payload.get("step") != 300:
        print(json.dumps({"refusing": "checkpoint step is not 300"}))
        return 2
    model = FSQCodec()
    missing, unexpected = model.load_state_dict(payload["model"], strict=False)
    if missing or unexpected:
        print(json.dumps({"refusing": "state dict does not match the FSQ module", "missing": list(missing), "unexpected": list(unexpected)}))
        return 2
    del payload
    print("phase A baseline", flush=True)
    baseline = _evaluate(model, validation)
    train_batches = _fixed_batches(train_rows, 4)
    print("phase B gradients", flush=True)
    gradient_study = _gradient_study(model, train_batches)
    weights = gradient_study["weights"]["weights"]
    print("phase C decoder", flush=True)
    responsiveness = _responsiveness(model, validation)
    allow, reason = _allow_training(gradient_study, responsiveness)
    gradient_report = {
        "experiment": "fsq-d3",
        "optimizer_step_applied_during_measurement": False,
        "path_used_for_coefficients": "decoder(tanh(encoder output)), rounding removed",
        "baseline_validation": baseline["metrics"],
        "gradient_study": gradient_study,
        "decoder_responsiveness_before_training": responsiveness,
        "training_allowed": allow,
        "training_allowed_reason": reason,
        "hashes": before,
    }
    _write_json(ROOT / "reports" / "md003d3_gradient_analysis.json", gradient_report)
    training = {
        "started": False,
        "extended_after_smoke": False,
        "steps_completed": 0,
        "selected_step": None,
        "reason": reason,
    }
    if allow:
        print("phase D smoke", flush=True)
        training = _train(model, train_rows, validation, weights)
        print("phase D evaluation", flush=True)
        trained = _evaluate(model, validation)
        print("phase C repeated on trained weights", flush=True)
        trained_response = _responsiveness(model, validation)
        trained_gradients = _gradient_study(model, train_batches, weights_already=gradient_study["weights"])
        gradient_report["gradient_balance_after_training"] = trained_gradients["weighted"]["summary"]
        gradient_report["decoder_responsiveness_after_training"] = trained_response
    else:
        trained = None
        trained_response = None
        trained_gradients = None
    _write_json(ROOT / "reports" / "md003d3_gradient_analysis.json", gradient_report)
    if _hashes() != before:
        print(json.dumps({"refusing": "a protected file changed during the run"}))
        return 2
    package = None if trained is None else _package(model)
    decisions = _decisions(baseline, trained, trained_response, training, package)
    results = {
        "experiment": "fsq-d3",
        "initialized_from_step": 300,
        "initialized_from_sha256": FSQ_D1_SHA256,
        "source_checkpoint_unchanged": True,
        "training": training,
        "baseline": baseline["metrics"],
        "candidate": None if trained is None else trained["metrics"],
        "decoder_responsiveness_after_training": trained_response,
        "gradient_balance_after_training": None if trained_gradients is None else trained_gradients["weighted"],
        "latency": None if trained is None else _latency(model, validation),
        "package": package,
        "decisions": decisions,
        "human_listening_scored": False,
        "codec_frozen": False,
        "test_split_used": False,
        "hashes_unchanged": True,
        "hashes": before,
    }
    _write_json(ROOT / "reports" / "md003d3_reconstruction_results.json", results)
    utilization = {"baseline": baseline["utilization"]}
    if trained is not None:
        utilization["candidate"] = trained["utilization"]
    utilization.update({
        "quantization_was_not_trained": True,
        "test_split_used": False,
        "hashes_unchanged": True,
    })
    _write_json(ROOT / "reports" / "md003d3_channel_utilization.json", utilization)
    if trained is not None:
        _listening(model, validation)
    else:
        _empty_listening()
    print(json.dumps({"decisions": decisions, "training": training["reason"], "steps": training["steps_completed"]}))
    return 0


def _allow_training(gradient_study: dict, responsiveness: dict) -> tuple[bool, str]:
    weighted = gradient_study["weighted"]["summary"]
    if not weighted["finite"] or gradient_study["weights"]["weight_capped"]["waveform_l1"]:
        return False, "weighted gradients were not finite or the waveform coefficient hit the cap"
    ratio = weighted["encoder_effective_norm_ratio_max_over_min"]
    if ratio is None or ratio > 10:
        return False, "waveform and spectral encoder gradients were not brought within 10x"
    if responsiveness["pretanh_saturated_fraction"] > 0.2 and responsiveness["max_output_change_at_latent_delta_0_5"] < 0.01:
        return False, "decoder tanh is saturated and does not respond to latent changes"
    return True, "coefficients equalize the measured encoder gradients and the output tanh is not saturated"


def _train(model, train_rows, validation, weights: dict) -> dict:
    hindi = [row for row in train_rows if row["language"] == "hindi"]
    english = [row for row in train_rows if row["language"] == "english"]
    selection_rows = {
        language: sorted((row for row in validation if row["language"] == language), key=lambda row: str(row["path"]))[: POLICY["selection_clips_per_language"]]
        for language in ("hindi", "english")
    }
    before = _selection(model, selection_rows)
    DESTINATION.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / "reports" / "md003d3" / "train.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")
    torch.manual_seed(POLICY["seed"])
    optimizer = torch.optim.Adam(model.parameters(), lr=POLICY["learning_rate"], betas=POLICY["betas"])
    rng = random.Random(POLICY["seed"])
    best_score = float("inf")
    best_step = None
    best_state = None
    after_smoke = None
    started = time.perf_counter()
    extended = False
    completed = 0
    stop_reason = "smoke_did_not_improve_waveform_reconstruction"
    model.train()
    for step in range(1, FULL_STEPS + 1):
        language = "hindi" if step % 2 == 1 else "english"
        pool = hindi if language == "hindi" else english
        waveform = _window(pool[rng.randrange(len(pool))]["path"], rng)
        optimizer.zero_grad(set_to_none=True)
        prediction = _forward(model, waveform, quantized=False)
        loss, stats = balanced_reconstruction_objective(prediction, waveform, weights)
        if not math.isfinite(float(loss.detach())) or not torch.isfinite(prediction).all():
            stop_reason = "non_finite_loss"
            break
        loss.backward()
        grad_norm = _total_grad_norm(model)
        if not _grads_finite(model) or grad_norm > 1e4:
            stop_reason = "non_finite_or_exploding_gradient"
            break
        optimizer.step()
        completed = step
        record = {"step": step, "language": language, "loss": float(loss.detach()), "grad_norm": grad_norm, "latent_abs_max": float(model.last_latent.abs().max()), **stats}
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if step % 50 == 0:
            print(f"fsq-d3 step {step} loss {record['loss']:.4f} wave {stats['waveform_l1']:.5f}", flush=True)
        if step == SMOKE_STEPS:
            after_smoke = _selection(model, selection_rows)
            improved = _smoke_improved(before, after_smoke)
            print(
                f"smoke selection improved={improved} l1 {after_smoke['mean_waveform_l1']:.5f} corr {after_smoke['mean_correlation']:.4f}",
                flush=True,
            )
            if not improved:
                stop_reason = "smoke_did_not_improve_waveform_reconstruction"
                _save(model, step, weights)
                break
            extended = True
            stop_reason = "completed_scheduled_steps"
        if step == SMOKE_STEPS or (extended and step % POLICY["validation_every_steps"] == 0):
            score, parts = _selection_score(model, selection_rows)
            print(f"selection {step} l1 {score:.5f} corr {parts['mean_correlation']:.4f}", flush=True)
            _save(model, step, weights)
            if math.isfinite(score) and score < best_score:
                best_score = score
                best_step = step
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best_state is None:
        best_step = completed
        best_score = None if after_smoke is None else after_smoke["mean_waveform_l1"]
    else:
        model.load_state_dict(best_state)
    _save(model, "best", weights, extra={"selected_step": best_step})
    _save(model, "last", weights, extra={"completed_step": completed})
    return {
        "started": True,
        "extended_after_smoke": extended,
        "steps_completed": completed,
        "scheduled_steps": FULL_STEPS,
        "smoke_steps": SMOKE_STEPS,
        "selected_step": best_step,
        "selection_waveform_l1": best_score,
        "selection_metric": "mean continuous-path waveform L1 on the first 8 sorted validation clips per language, up to 64 frames",
        "selection_before_training": before,
        "selection_after_smoke": after_smoke,
        "objective_weights": weights,
        "weight_schedule": "constant_after_initial_measurement",
        "learning_rate": POLICY["learning_rate"],
        "betas": list(POLICY["betas"]),
        "seed": POLICY["seed"],
        "batch_size": 1,
        "frames_per_step": TRAIN_FRAMES,
        "initialized_from": "md003d1 step 300 weights, new Adam state",
        "quantization_in_training_path": False,
        "training_seconds": time.perf_counter() - started,
        "peak_rss_bytes": _peak_rss(),
        "hardware": platform.platform(),
        "reason": stop_reason,
        "checkpoint_dir": str(DESTINATION.relative_to(ROOT)),
        "checkpoint_sha256": file_sha256(DESTINATION / "best.pt"),
    }


def _smoke_improved(before: dict, after: dict) -> bool:
    for language in ("hindi", "english"):
        if after["languages"][language]["correlation"] < before["languages"][language]["correlation"] - 0.02:
            return False
    gain = after["mean_correlation"] - before["mean_correlation"]
    l1_reduced = all(
        after["languages"][language]["waveform_l1"] <= before["languages"][language]["waveform_l1"] * 0.95
        for language in ("hindi", "english")
    )
    return gain >= 0.02 or (l1_reduced and gain >= 0)


def _selection_score(model, rows: dict) -> tuple[float, dict]:
    measured = _selection(model, rows)
    return measured["mean_waveform_l1"], measured


def _selection(model, rows: dict) -> dict:
    was_training = model.training
    model.eval()
    languages = {}
    with torch.inference_mode():
        for language, pool in rows.items():
            l1_values = []
            correlations = []
            for row in pool:
                audio = _read(row["path"])
                frames = min(EVAL_FRAMES, audio.size // HOP)
                waveform = torch.from_numpy(audio[: frames * HOP]).view(1, 1, -1)
                prediction = _forward(model, waveform, quantized=False)
                reconstruction = prediction.squeeze().numpy()
                reference = audio[: reconstruction.shape[0]]
                l1_values.append(waveform_l1(reference, reconstruction))
                correlations.append(_correlation(reference, reconstruction))
            languages[language] = {
                "waveform_l1": sum(l1_values) / len(l1_values),
                "correlation": sum(correlations) / len(correlations),
            }
    if was_training:
        model.train()
    return {
        "languages": languages,
        "mean_waveform_l1": 0.5 * (languages["hindi"]["waveform_l1"] + languages["english"]["waveform_l1"]),
        "mean_correlation": 0.5 * (languages["hindi"]["correlation"] + languages["english"]["correlation"]),
    }


def _gradient_study(model, batches: list[dict], weights_already: dict | None = None) -> dict:
    model.train()
    quantized_records = [_component_records(model, batch, quantized=True) for batch in batches]
    continuous_records = [_component_records(model, batch, quantized=False) for batch in batches]
    continuous_summary = _component_summary(continuous_records)
    norms = {name: continuous_summary[name]["encoder_grad_norm"] for name in COMPONENT_NAMES}
    chosen = weights_already or reconstruction_balance_weights(norms)
    weighted_records = [_weighted_records(model, batch, chosen["weights"]) for batch in batches]
    model.zero_grad(set_to_none=True)
    model.eval()
    return {
        "fixed_training_batches": [{"language": batch["language"], "path": batch["path"]} for batch in batches],
        "quantized_path": {"summary": _component_summary(quantized_records), "batches": _public_records(quantized_records)},
        "continuous_path": {"summary": continuous_summary, "batches": _public_records(continuous_records)},
        "weights": chosen,
        "weighted": {"summary": _weighted_summary(weighted_records), "batches": weighted_records},
        "original_objective_effective_encoder_grad_norms": _original_effective(continuous_summary),
    }


def _component_records(model, batch: dict, quantized: bool) -> dict:
    prediction = _forward(model, batch["waveform"], quantized=quantized)
    wave, log_magnitude, convergence, silent_frames, active_frames = reconstruction_components(prediction, batch["waveform"])
    terms = {"waveform_l1": wave, "log_magnitude": log_magnitude, "spectral_convergence": convergence}
    parts = {}
    stored = {}
    for name, term in terms.items():
        model.zero_grad(set_to_none=True)
        term.backward(retain_graph=True)
        parts[name] = {"value": float(term.detach()), **_grad_groups(model)}
        if name in {"waveform_l1", "spectral_convergence"}:
            stored[name] = _flat_grad(model.encoder)
    model.zero_grad(set_to_none=True)
    cosine = _cosine(stored.get("waveform_l1"), stored.get("spectral_convergence"))
    return {
        "language": batch["language"],
        "quantized": quantized,
        "silent_frames": silent_frames,
        "active_frames": active_frames,
        "components": parts,
        "encoder_grad_cosine_waveform_vs_spectral_convergence": cosine,
    }


def _weighted_records(model, batch: dict, weights: dict) -> dict:
    prediction = _forward(model, batch["waveform"], quantized=False)
    wave, log_magnitude, convergence, _silent, _active = reconstruction_components(prediction, batch["waveform"])
    terms = {"waveform_l1": wave, "log_magnitude": log_magnitude, "spectral_convergence": convergence}
    individual = {}
    weighted_vectors = []
    for name, term in terms.items():
        model.zero_grad(set_to_none=True)
        (weights[name] * term).backward(retain_graph=True)
        groups = _grad_groups(model)
        individual[name] = {
            "loss_value": float(term.detach()),
            "weight": weights[name],
            "weighted_loss_value": float((weights[name] * term).detach()),
            "encoder_grad_norm": groups["encoder"]["grad_norm"],
            "decoder_grad_norm": groups["decoder"]["grad_norm"],
            "finite": groups["finite"],
        }
        weighted_vectors.append(_flat_grad(model.encoder))
    total = weights["waveform_l1"] * wave + weights["log_magnitude"] * log_magnitude + weights["spectral_convergence"] * convergence
    model.zero_grad(set_to_none=True)
    total.backward()
    combined = _grad_groups(model)
    stacked = torch.stack(weighted_vectors)
    separate_norm = float(torch.linalg.norm(stacked.sum(dim=0)))
    model.zero_grad(set_to_none=True)
    return {
        "language": batch["language"],
        "individual": individual,
        "combined_encoder_grad_norm": combined["encoder"]["grad_norm"],
        "combined_decoder_grad_norm": combined["decoder"]["grad_norm"],
        "sum_of_separate_encoder_grad_vectors_norm": separate_norm,
        "encoder_cancellation_ratio": combined["encoder"]["grad_norm"] / separate_norm if separate_norm else None,
        "finite": combined["finite"],
    }


def _responsiveness(model, rows: list[dict]) -> dict:
    model.eval()
    languages = {}
    outputs = {}
    with torch.inference_mode():
        for language in ("hindi", "english"):
            row = next(item for item in rows if item["language"] == language)
            audio = _read(row["path"])
            frames = min(EVAL_FRAMES, audio.size // HOP)
            waveform = torch.from_numpy(audio[: frames * HOP]).view(1, 1, -1)
            latent = model.encoder(waveform)[..., :frames]
            base_input = torch.tanh(latent)
            base = model.decoder(base_input)[..., : waveform.shape[-1]]
            channels = []
            for channel in range(latent.shape[1]):
                deltas = {}
                for delta in (0.25, 0.5, 1.0):
                    shifted = latent.clone()
                    shifted[:, channel] = shifted[:, channel] + delta
                    moved = model.decoder(torch.tanh(shifted))[..., : waveform.shape[-1]]
                    deltas[str(delta)] = {
                        "max_abs_output_change": float((moved - base).abs().max()),
                        "output_correlation_with_unperturbed": _correlation(base.squeeze().numpy(), moved.squeeze().numpy()),
                    }
                channels.append({"dimension": channel, "deltas": deltas})
            activations, saturated = _decoder_activations(model, base_input)
            reference = waveform.squeeze().numpy()
            reconstruction = base.squeeze().numpy()
            languages[language] = {
                "reference": _array_stats(reference),
                "decoder_output": _array_stats(reconstruction),
                "correlation_with_reference": _correlation(reference, reconstruction),
                "channels": channels,
                "max_output_change_at_latent_delta_0_5": max(item["deltas"]["0.5"]["max_abs_output_change"] for item in channels),
                "activations": activations,
                "pretanh_saturated_fraction": saturated,
            }
            outputs[language] = reconstruction
    length = min(outputs["hindi"].shape[0], outputs["english"].shape[0])
    output_weight = model.decoder.output[-1].conv.weight.detach()
    input_weight = model.decoder.input[0].conv.weight.detach()
    max_change = max(item["max_output_change_at_latent_delta_0_5"] for item in languages.values())
    saturated = max(item["pretanh_saturated_fraction"] for item in languages.values())
    return {
        "perturbation": "add a constant to one raw encoder channel, then pass tanh of that tensor to the decoder",
        "languages": {language: {key: value for key, value in payload.items() if key != "channels"} | {"channel_count": len(payload["channels"]), "largest_channel_at_delta_0_5": max(payload["channels"], key=lambda item: item["deltas"]["0.5"]["max_abs_output_change"])} for language, payload in languages.items()},
        "channel_details": {language: payload["channels"] for language, payload in languages.items()},
        "hindi_vs_english_output_correlation": _correlation(outputs["hindi"][:length], outputs["english"][:length]),
        "max_output_change_at_latent_delta_0_5": max_change,
        "pretanh_saturated_fraction": saturated,
        "decoder_output_conv_weight_norm": float(output_weight.norm()),
        "decoder_input_conv_weight_norm": float(input_weight.norm()),
        "interpretation": _responsiveness_interpretation(max_change, saturated),
    }


def _responsiveness_interpretation(max_change: float, saturated: float) -> str:
    if saturated > 0.2 and max_change < 0.01:
        return "the output tanh is saturated and a large latent shift barely moves the waveform"
    if max_change < 0.01:
        return "the trained decoder emits a small unsaturated waveform, so latent shifts barely move it; this is a collapsed set of weights, not a saturated output"
    return "latent shifts change the decoder waveform"


def _decoder_activations(model, decoder_input: torch.Tensor) -> tuple[dict, float]:
    captured = {}

    def hook(name):
        def remember(_module, _inputs, output):
            captured[name] = output.detach()
        return remember

    handles = [model.decoder.input.register_forward_hook(hook("input"))]
    for index, block in enumerate(model.decoder.blocks):
        for part in ("smooth", "res0", "res1"):
            handles.append(block[part].register_forward_hook(hook(f"block{index}_{part}")))
    handles.append(model.decoder.output.register_forward_hook(hook("pretanh")))
    try:
        model.decoder(decoder_input)
    finally:
        for handle in handles:
            handle.remove()
    stats = {name: _tensor_stats(tensor) for name, tensor in captured.items()}
    pretanh = captured["pretanh"]
    saturated = float((pretanh.abs() > 1.5).float().mean())
    return stats, saturated


def _evaluate(model, rows: list[dict]) -> dict:
    model.eval()
    totals = {path: {language: [] for language in ("hindi", "english")} for path in ("continuous", "quantized")}
    counts = {language: [Counter() for _ in LEVELS] for language in ("hindi", "english")}
    quartiles = [[Counter() for _ in range(4)] for _ in LEVELS]
    latent_abs = [[] for _ in LEVELS]
    with torch.inference_mode():
        for index, row in enumerate(rows, start=1):
            audio = _read(row["path"])
            frames = min(EVAL_FRAMES, audio.size // HOP)
            if frames * HOP < 24000:
                continue
            waveform = torch.from_numpy(audio[: frames * HOP]).view(1, 1, -1)
            latent = model.encoder(waveform)[..., :frames]
            continuous = model.decoder(torch.tanh(latent))[..., : waveform.shape[-1]]
            quantized, codes = model.quantizer(latent)
            quantized_audio = model.decoder(quantized)[..., : waveform.shape[-1]]
            reference = audio[: continuous.shape[-1]]
            totals["continuous"][row["language"]].append(_clip_metrics(reference, continuous.squeeze().numpy()))
            totals["quantized"][row["language"]].append(_clip_metrics(reference, quantized_audio.squeeze().numpy()))
            code_rows = codes[0]
            latent_rows = latent[0]
            edges = [0, frames // 4, frames // 2, 3 * frames // 4, frames]
            for dimension, level in enumerate(LEVELS):
                values = [int(value) for value in code_rows[dimension].tolist()]
                counts[row["language"]][dimension].update(values)
                latent_abs[dimension].extend(float(value) for value in latent_rows[dimension].abs().tolist())
                for quartile in range(4):
                    quartiles[dimension][quartile].update(values[edges[quartile]:edges[quartile + 1]])
            if index % 50 == 0:
                print(f"evaluated {index}", flush=True)
    metrics = {
        path: {
            language: _average(items) | {"clips": len(items), "length_mismatches": sum(not item["length_match"] for item in items)}
            for language, items in languages.items()
        }
        for path, languages in totals.items()
    }
    return {"metrics": metrics, "utilization": _utilization(counts, quartiles, latent_abs)}


def _clip_metrics(reference, reconstruction) -> dict:
    audit = scale_audit(reference, reconstruction)
    intelligibility = stoi_pair(reference, reconstruction, SAMPLE_RATE)
    window = torch.hann_window(1024)
    true_spec = torch.stft(torch.from_numpy(np.ascontiguousarray(reference, dtype=np.float32)), 1024, 256, window=window, return_complex=True).abs()
    pred_spec = torch.stft(torch.from_numpy(np.ascontiguousarray(reconstruction, dtype=np.float32)), 1024, 256, window=window, return_complex=True).abs()
    from microduplex.codec.objectives import stable_spectral_convergence

    convergence, _silent, _active = stable_spectral_convergence(true_spec, pred_spec)
    reference_rms = _rms(reference)
    reconstruction_rms = _rms(reconstruction)
    return {
        "snr_db": audit["reported_snr_db"],
        "stoi": intelligibility["stoi"] if intelligibility["status"] == "valid" else None,
        "estoi": intelligibility["estoi"] if intelligibility["status"] == "valid" else None,
        "correlation": _correlation(reference, reconstruction),
        "waveform_l1": waveform_l1(reference, reconstruction),
        "spectral_convergence": float(convergence),
        "rms_ratio": reconstruction_rms / reference_rms if reference_rms else None,
        "length_match": len(reference) == len(reconstruction),
    }


def _utilization(counts, quartiles, latent_abs) -> dict:
    dimensions = []
    for dimension, level in enumerate(LEVELS):
        combined = Counter()
        for language in ("hindi", "english"):
            combined.update(counts[language][dimension])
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
                    "center_bin_percentage": _share(counts[language][dimension], center),
                    "perplexity": math.exp(_entropy(counts[language][dimension])) if counts[language][dimension] else 0.0,
                }
                for language in ("hindi", "english")
            },
            "center_bin_percentage_by_time_quartile": [_share(quartiles[dimension][quartile], center) for quartile in range(4)],
            "encoder_abs_mean": sum(latent_abs[dimension]) / len(latent_abs[dimension]) if latent_abs[dimension] else None,
            "encoder_abs_max": max(latent_abs[dimension]) if latent_abs[dimension] else None,
        })
    return {
        "summary": {
            "channels_over_99_percent_center": sum(item["center_bin_percentage"] > 0.99 for item in dimensions),
            "mean_center_bin_percentage": sum(item["center_bin_percentage"] for item in dimensions) / len(dimensions),
        },
        "dimensions": dimensions,
    }


def _decisions(baseline: dict, trained: dict | None, response: dict | None, training: dict, package: dict | None) -> dict:
    package_bytes = None if package is None else package["package_bytes"]
    unquantized_works = False
    quantization_preserves = False
    if trained is not None:
        current = trained["metrics"]["continuous"]
        previous = baseline["metrics"]["continuous"]
        unquantized_works = all(
            current[language]["correlation"] >= 0.15 and current[language]["waveform_l1"] <= previous[language]["waveform_l1"]
            for language in ("hindi", "english")
        )
        quantized = trained["metrics"]["quantized"]
        quantization_preserves = unquantized_works and all(
            abs(quantized[language]["correlation"] - current[language]["correlation"]) <= 0.05
            and quantized[language]["waveform_l1"] <= current[language]["waveform_l1"] * 1.2
            for language in ("hindi", "english")
        )
    responds = bool(response and response["max_output_change_at_latent_delta_0_5"] >= 0.01)
    within_limit = bool(package_bytes is not None and package_bytes < PACKAGE_LIMIT_BYTES)
    return {
        "unquantized_reconstruction_works": unquantized_works,
        "decoder_responds_to_latent": responds,
        "fsq_quantization_preserves_reconstruction": quantization_preserves,
        "hindi_intelligible": False,
        "english_intelligible": False,
        "intelligibility_reason": "no listening scores were collected",
        "package_within_200mb": within_limit,
        "package_bytes": package_bytes,
        "codec_frozen": False,
        "training_extended": training.get("extended_after_smoke", False),
        "meaningful_correlation_threshold": 0.15,
    }


def _package(model) -> dict:
    config = architecture_summary()
    config_path = ROOT / "reports" / "md003d3_fsq_config.json"
    _write_json(config_path, config)
    weights_path = ROOT / "reports" / "md003d3_fsq.int8.pt"
    weights_bytes = _write_int8(model, weights_path)
    total = weights_bytes + config_path.stat().st_size
    return {"int8_bytes": weights_bytes, "config_bytes": config_path.stat().st_size, "package_bytes": total, "limit_bytes": PACKAGE_LIMIT_BYTES, "within_limit": total < PACKAGE_LIMIT_BYTES}


def _latency(model, rows) -> dict:
    audio = None
    for row in rows:
        candidate = _read(row["path"])
        if candidate.size >= HOP * EVAL_FRAMES:
            audio = candidate[: HOP * EVAL_FRAMES]
            break
    waveform = torch.from_numpy(audio).view(1, 1, -1)
    model.eval()
    with torch.inference_mode():
        started = time.perf_counter()
        _forward(model, waveform, quantized=False)
        continuous_seconds = time.perf_counter() - started
        started = time.perf_counter()
        codes = model.encode_frames(waveform)
        encode_seconds = time.perf_counter() - started
        started = time.perf_counter()
        offline = model.decode_frames(codes)
        decode_seconds = time.perf_counter() - started
        streamed = stream_roundtrip(model, waveform)
    return {
        "samples": int(audio.size),
        "continuous_forward_seconds": continuous_seconds,
        "encode_seconds": encode_seconds,
        "decode_seconds": decode_seconds,
        "offline_vs_streaming_max_abs": float((offline - streamed).abs().max()),
        "host": "desktop CPU, not a phone",
        "full_duplex": False,
    }


def _listening(model, rows) -> None:
    raw = ROOT / "reports" / "md003d3" / "listening"
    raw.mkdir(parents=True, exist_ok=True)
    manifest = []
    model.eval()
    for language in ("hindi", "english"):
        pool = [row for row in rows if row["language"] == language]
        chosen = (pool[0], pool[len(pool) // 2])
        for index, row in enumerate(chosen):
            audio = _read(row["path"])[: HOP * EVAL_FRAMES]
            waveform = torch.from_numpy(audio).view(1, 1, -1)
            with torch.inference_mode():
                continuous = _forward(model, waveform, quantized=False).squeeze().numpy()
                quantized = _forward(model, waveform, quantized=True).squeeze().numpy()
            sample_id = f"{language}-{index:02d}"
            paths = {
                "source": raw / f"{sample_id}-source.wav",
                "unquantized": raw / f"{sample_id}-unquantized.wav",
                "quantized": raw / f"{sample_id}-quantized.wav",
            }
            _write_wav(paths["source"], audio[: continuous.shape[0]])
            _write_wav(paths["unquantized"], continuous)
            _write_wav(paths["quantized"], quantized)
            for role, path in paths.items():
                manifest.append({"sample_id": sample_id, "language": language, "role": role, "path": str(path.relative_to(ROOT)), "listener_score": ""})
    _write_listening(manifest)


def _empty_listening() -> None:
    _write_listening([])


def _write_listening(manifest: list[dict]) -> None:
    path = ROOT / "reports" / "md003d3_listening_manifest.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "language", "role", "path", "listener_score"])
        writer.writeheader()
        writer.writerows(manifest)


def _forward(model, waveform: torch.Tensor, quantized: bool) -> torch.Tensor:
    frames = waveform.shape[-1] // HOP
    trimmed = waveform[..., : frames * HOP]
    latent = model.encoder(trimmed)[..., :frames]
    model.last_latent = latent.detach()
    if quantized:
        values, codes = model.quantizer(latent)
        model.last_codes = codes.detach()
        return model.decoder(values)[..., : trimmed.shape[-1]]
    model.last_codes = None
    return model.decoder(torch.tanh(latent))[..., : trimmed.shape[-1]]


def _fixed_batches(rows: list[dict], count: int) -> list[dict]:
    batches = []
    for language in ("hindi", "english"):
        pool = sorted((row for row in rows if row["language"] == language), key=lambda row: str(row["path"]))[:count]
        for row in pool:
            batches.append({
                "language": language,
                "path": str(Path(row["path"]).relative_to(ROOT)),
                "waveform": torch.from_numpy(_read(row["path"])[: HOP * TRAIN_FRAMES]).view(1, 1, -1),
            })
    return batches


def _window(path: Path, rng: random.Random) -> torch.Tensor:
    samples = torch.from_numpy(_read(path))
    need = HOP * TRAIN_FRAMES
    if samples.numel() <= need:
        samples = torch.nn.functional.pad(samples, (0, need - samples.numel()))
        start = 0
    else:
        start = rng.randrange(0, samples.numel() - need + 1) // HOP * HOP
    return samples[start:start + need].view(1, 1, -1)


def _save(model, step, weights: dict, extra: dict | None = None) -> None:
    name = "best.pt" if step == "best" else "last.pt" if step == "last" else f"step_{int(step):04d}.pt"
    destination = DESTINATION / name
    issues = d3_destination_issues(destination)
    if issues:
        raise RuntimeError(",".join(issues))
    payload = {
        "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "step": step,
        "seed": POLICY["seed"],
        "experiment": "fsq-d3",
        "objective_weights": weights,
        "initialized_from_sha256": FSQ_D1_SHA256,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, destination)


def _component_summary(records: list[dict]) -> dict:
    summary = {}
    for name in COMPONENT_NAMES:
        values = [record["components"][name] for record in records]
        summary[name] = {
            "loss_value": _mean(item["value"] for item in values),
            "encoder_grad_norm": _mean(item["encoder"]["grad_norm"] for item in values),
            "decoder_grad_norm": _mean(item["decoder"]["grad_norm"] for item in values),
        }
    summary["encoder_grad_cosine_waveform_vs_spectral_convergence"] = _mean(
        record["encoder_grad_cosine_waveform_vs_spectral_convergence"] for record in records
    )
    summary["finite"] = all(record["components"][name]["finite"] for record in records for name in COMPONENT_NAMES)
    return summary


def _weighted_summary(records: list[dict]) -> dict:
    summary = {}
    for name in COMPONENT_NAMES:
        summary[name] = {
            "loss_value": _mean(record["individual"][name]["loss_value"] for record in records),
            "weighted_loss_value": _mean(record["individual"][name]["weighted_loss_value"] for record in records),
            "encoder_grad_norm": _mean(record["individual"][name]["encoder_grad_norm"] for record in records),
            "decoder_grad_norm": _mean(record["individual"][name]["decoder_grad_norm"] for record in records),
        }
    norms = [summary[name]["encoder_grad_norm"] for name in COMPONENT_NAMES]
    positive = [norm for norm in norms if norm > 0]
    summary["combined_encoder_grad_norm"] = _mean(record["combined_encoder_grad_norm"] for record in records)
    summary["combined_decoder_grad_norm"] = _mean(record["combined_decoder_grad_norm"] for record in records)
    summary["encoder_cancellation_ratio"] = _mean(record["encoder_cancellation_ratio"] for record in records)
    summary["encoder_effective_norm_ratio_max_over_min"] = max(positive) / min(positive) if positive else None
    summary["finite"] = all(record["finite"] for record in records)
    return summary


def _original_effective(summary: dict) -> dict:
    return {
        "waveform_l1": summary["waveform_l1"]["encoder_grad_norm"],
        "log_magnitude_divided_by_3": summary["log_magnitude"]["encoder_grad_norm"] / 3,
        "spectral_convergence_divided_by_3": summary["spectral_convergence"]["encoder_grad_norm"] / 3,
        "note": "The MD-003D1 total is waveform plus one third of log-magnitude plus one third of spectral convergence.",
    }


def _public_records(records: list[dict]) -> list[dict]:
    public = []
    for record in records:
        public.append({
            "language": record["language"],
            "silent_frames": record["silent_frames"],
            "active_frames": record["active_frames"],
            "encoder_grad_cosine_waveform_vs_spectral_convergence": record["encoder_grad_cosine_waveform_vs_spectral_convergence"],
            "components": record["components"],
        })
    return public


def _grad_groups(model) -> dict:
    def norm(module):
        total = 0.0
        for parameter in module.parameters():
            if parameter.grad is not None:
                total += float(parameter.grad.detach().pow(2).sum())
        return {"grad_norm": math.sqrt(total)}

    finite = all(bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters() if parameter.grad is not None)
    return {"encoder": norm(model.encoder), "decoder": norm(model.decoder), "finite": finite}


def _flat_grad(module) -> torch.Tensor:
    parts = []
    for parameter in module.parameters():
        if parameter.grad is None:
            parts.append(torch.zeros(parameter.numel()))
        else:
            parts.append(parameter.grad.detach().reshape(-1).cpu())
    return torch.cat(parts)


def _cosine(left: torch.Tensor | None, right: torch.Tensor | None) -> float | None:
    if left is None or right is None:
        return None
    denominator = float(torch.linalg.norm(left) * torch.linalg.norm(right))
    if denominator == 0:
        return None
    return float(torch.dot(left, right) / denominator)


def _total_grad_norm(model) -> float:
    total = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            total += float(parameter.grad.detach().pow(2).sum())
    return math.sqrt(total)


def _grads_finite(model) -> bool:
    return all(parameter.grad is None or bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters())


def _tensor_stats(tensor: torch.Tensor) -> dict:
    finite = tensor[torch.isfinite(tensor)]
    return {
        "std": float(finite.std()) if finite.numel() > 1 else 0.0,
        "rms": float(finite.pow(2).mean().sqrt()) if finite.numel() else None,
        "peak": float(finite.abs().max()) if finite.numel() else None,
        "min": float(finite.min()) if finite.numel() else None,
        "max": float(finite.max()) if finite.numel() else None,
    }


def _array_stats(values) -> dict:
    array_values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array_values.mean()),
        "std": float(array_values.std()),
        "rms": _rms(array_values),
        "min": float(array_values.min()),
        "max": float(array_values.max()),
    }


def _average(items: list[dict]) -> dict:
    if not items:
        return {}
    result = {}
    for key in items[0]:
        if isinstance(items[0][key], bool):
            continue
        values = [item[key] for item in items if item[key] is not None]
        result[key] = sum(values) / len(values) if values else None
    result["stoi_clips"] = sum(item["stoi"] is not None for item in items)
    return result


def _mean(values) -> float | None:
    numbers = [value for value in values if value is not None]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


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
    array_values = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(array_values * array_values))) if array_values.size else 0.0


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


def _read(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        if handle.getframerate() != SAMPLE_RATE or handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise RuntimeError(f"unexpected wav format: {path}")
        raw = handle.readframes(handle.getnframes())
    return np.ascontiguousarray(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)


def _write_wav(path: Path, samples) -> None:
    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    pcm = array("h", (int(max(-32768, min(32767, round(float(value) * 32767)))) for value in values))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def _write_int8(model, path: Path) -> int:
    payload = {}
    for name, tensor in model.state_dict().items():
        if not tensor.dtype.is_floating_point:
            continue
        scale = tensor.detach().abs().max().clamp(min=1e-8) / 127
        payload[name] = {
            "values": torch.clamp(torch.round(tensor.detach() / scale), -127, 127).to(torch.int8).cpu(),
            "scale": scale.cpu(),
        }
    torch.save(payload, path)
    return path.stat().st_size


def _hashes() -> dict:
    return {
        "fsq": file_sha256(FSQ_PATH),
        "c3": file_sha256(C3_PATH),
        "c3d": file_sha256(C3D_PATH),
        "train_manifest": file_sha256(ROOT / "datasets" / "external" / "fleurs" / "manifest.jsonl"),
        "eval_manifest": file_sha256(ROOT / "datasets" / "external" / "fleurs" / "eval_manifest.jsonl"),
    }


def _protection_issues(hashes: dict) -> list[str]:
    issues = []
    if hashes["fsq"] != FSQ_D1_SHA256:
        issues.append("fsq_checkpoint_hash_mismatch")
    if hashes["c3"] != C3_SHA256:
        issues.append("c3_checkpoint_hash_mismatch")
    if hashes["c3d"] != C3D_SHA256:
        issues.append("c3d_checkpoint_hash_mismatch")
    if hashes["train_manifest"] != TRAIN_MANIFEST_SHA256 or hashes["eval_manifest"] != EVAL_MANIFEST_SHA256:
        issues.append("manifest_hash_mismatch")
    return issues


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _peak_rss() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


if __name__ == "__main__":
    raise SystemExit(main())
