"""Read-only RVQ collapse diagnostics for the original C3 and C3-D checkpoints.

This script does not train, step an optimizer, replace codebook rows, or save a checkpoint.
"""

from __future__ import annotations

import json
import math
import wave
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from microduplex.c3_guard import ORIGINAL_C3_SHA256, file_sha256  # noqa: E402
from microduplex.codec.model import HOP, build_codec  # noqa: E402
from microduplex.codec.size import CODEBOOK_SIZE, CODEBOOKS, LATENT, variant_table  # noqa: E402
from microduplex.fleurs_train import precheck  # noqa: E402

CHECKPOINTS = {
    "c3": ROOT / "checkpoints" / "md003b3" / "c3" / "best.pt",
    "c3d": ROOT / "checkpoints" / "md003c2" / "c3d" / "best.pt",
}
C3D_SHA256 = "47fd9a5cc4a650a1f3ed66c694c59fcdb76922a0343e47f96b6f78762a70750a"
FRAMES = 4


def main() -> int:
    before = {name: file_sha256(path) for name, path in CHECKPOINTS.items()}
    if before["c3"] != ORIGINAL_C3_SHA256 or before["c3d"] != C3D_SHA256:
        print(json.dumps({"refusing": "checkpoint hash mismatch", "hashes": before}))
        return 2
    checked = precheck(ROOT)
    if not checked["ok"]:
        print(json.dumps({"precheck_failed": checked["issues"]}))
        return 2
    variant = next(row for row in variant_table() if row["id"] == "c3")
    validation = [row for row in checked["rows"]["validation"] if row["language"] in ("hindi", "english")]
    train = [row for row in checked["rows"]["train"] if row["language"] in ("hindi", "english")]
    measured = {}
    for name, path in CHECKPOINTS.items():
        print(f"measuring {name}", flush=True)
        measured[name] = _measure(path, variant, validation, train)
        if file_sha256(path) != before[name]:
            print(json.dumps({"refusing": f"{name} changed during diagnosis"}))
            return 2
    competition = _replacement_competition(variant, train)
    _write(measured, competition, before)
    after = {name: file_sha256(path) for name, path in CHECKPOINTS.items()}
    print(json.dumps({"hashes_unchanged": after == before, "c3": after["c3"], "c3d": after["c3d"]}))
    return 0


def _measure(path: Path, variant: dict, validation: list[dict], train: list[dict]) -> dict:
    payload = torch.load(path, map_location="cpu")
    model = build_codec(variant)
    model.load_state_dict(payload["model"])
    optimizer_rows = _adam_rows(model, payload.get("optimizer"))
    del payload
    model.eval()
    assignments, residuals, reconstruction = _collect(model, validation)
    embeddings = _embeddings(model, assignments)
    gradients = _gradients(model, train)
    return {
        "assignment": assignments,
        "residuals": residuals,
        "embeddings": embeddings,
        "reconstruction": reconstruction,
        "gradients": gradients,
        "adam_rows_with_moment": optimizer_rows,
        "optimizer_step_applied": False,
        "rows_replaced": False,
    }


def _collect(model, rows: list[dict]) -> tuple[dict, dict, dict]:
    counts = [Counter() for _ in range(CODEBOOKS)]
    sums = [torch.zeros(LATENT) for _ in range(CODEBOOKS)]
    squares = [torch.zeros(()) for _ in range(CODEBOOKS)]
    norms = [[] for _ in range(CODEBOOKS)]
    errors = [[] for _ in range(CODEBOOKS)]
    nearest = [[] for _ in range(CODEBOOKS)]
    second = [[] for _ in range(CODEBOOKS)]
    totals = {language: [] for language in ("hindi", "english")}
    with torch.inference_mode():
        for row in rows:
            waveform = _window(row["path"], FRAMES)
            prediction, penalty = model(waveform)
            indices = model.quantizer.last_indices[0]
            for book in range(CODEBOOKS):
                flat = model.quantizer.last_stage_residuals[book].transpose(1, 2).reshape(-1, LATENT)
                counts[book].update(int(value) for value in indices[book].tolist())
                distance = _distances(flat, model.quantizer.codebooks[book].weight)
                order = distance.clamp(min=0).sqrt().topk(k=2, largest=False).values
                chosen = model.quantizer.codebooks[book].weight[indices[book].reshape(-1)]
                sums[book] += flat.sum(dim=0)
                squares[book] += flat.pow(2).sum()
                norms[book].extend(flat.norm(dim=1).tolist())
                errors[book].extend((flat - chosen).norm(dim=1).tolist())
                nearest[book].extend(order[:, 0].tolist())
                second[book].extend(order[:, 1].tolist())
            reference = waveform[0, 0, : prediction.shape[-1]]
            reconstruction = prediction[0, 0]
            totals[row["language"]].append({
                "reference_std": float(reference.std()),
                "reconstruction_std": float(reconstruction.std()),
                "reconstruction_peak": float(reconstruction.abs().max()),
                "waveform_l1": float((reconstruction - reference).abs().mean()),
                "correlation": _correlation(reference, reconstruction),
                "vq_loss": float(penalty),
            })
    books = []
    for book, counter in enumerate(counts):
        total = sum(counter.values()) or 1
        probabilities = [count / total for count in counter.values()]
        entropy = -sum(probability * math.log(probability) for probability in probabilities if probability > 0)
        active = counter.most_common()
        books.append({
            "codebook": book,
            "tokens": total,
            "active_entries": len(counter),
            "dead_entries": CODEBOOK_SIZE - len(counter),
            "dead_code_fraction": 1 - len(counter) / CODEBOOK_SIZE,
            "perplexity": math.exp(entropy),
            "token_entropy_nats": entropy,
            "most_used_percentage": active[0][1] / total,
            "least_used_active_percentage": active[-1][1] / total,
            "assignment_histogram": {str(code): count for code, count in active[:16]},
        })
    residual_books = []
    frames = len(norms[0])
    for book in range(CODEBOOKS):
        mean = sums[book] / frames
        variance = float(squares[book] / frames - mean.pow(2).sum())
        residual_books.append({
            "codebook": book,
            "residual_mean_abs": float(mean.abs().mean()),
            "residual_std": math.sqrt(max(variance, 0.0) / LATENT),
            "residual_l2_mean": float(sum(norms[book]) / frames),
            "residual_l2_p50": _percentile(norms[book], 0.5),
            "quantization_error_l2_mean": float(sum(errors[book]) / frames),
            "nearest_entry_distance_mean": float(sum(nearest[book]) / frames),
            "second_nearest_distance_mean": float(sum(second[book]) / frames),
        })
    assignment = {"frames": FRAMES, "clips": len(rows), "codebooks": books, "counts": counts}
    return assignment, {"frames_per_clip": FRAMES, "clips": len(rows), "codebooks": residual_books}, {language: _average(items) for language, items in totals.items() if items}


def _assignments(model, rows: list[dict]) -> dict:
    counts = [Counter() for _ in range(CODEBOOKS)]
    with torch.inference_mode():
        for row in rows:
            waveform = _window(row["path"], FRAMES)
            model.quantizer(model.encoder(waveform)[..., :FRAMES])
            indices = model.quantizer.last_indices[0]
            for book in range(CODEBOOKS):
                counts[book].update(int(value) for value in indices[book].tolist())
    books = []
    for book, counter in enumerate(counts):
        total = sum(counter.values()) or 1
        probabilities = [count / total for count in counter.values()]
        entropy = -sum(probability * math.log(probability) for probability in probabilities if probability > 0)
        active = counter.most_common()
        books.append({
            "codebook": book,
            "tokens": total,
            "active_entries": len(counter),
            "dead_entries": CODEBOOK_SIZE - len(counter),
            "dead_code_fraction": 1 - len(counter) / CODEBOOK_SIZE,
            "perplexity": math.exp(entropy),
            "token_entropy_nats": entropy,
            "most_used_percentage": active[0][1] / total,
            "least_used_active_percentage": active[-1][1] / total,
            "assignment_histogram": {str(code): count for code, count in active[:16]},
        })
    return {"frames": FRAMES, "clips": len(rows), "codebooks": books, "counts": counts}


def _residuals(model, rows: list[dict]) -> dict:
    sums = [torch.zeros(LATENT) for _ in range(CODEBOOKS)]
    squares = [torch.zeros(()) for _ in range(CODEBOOKS)]
    norms = [[] for _ in range(CODEBOOKS)]
    errors = [[] for _ in range(CODEBOOKS)]
    nearest = [[] for _ in range(CODEBOOKS)]
    second = [[] for _ in range(CODEBOOKS)]
    total = 0
    with torch.inference_mode():
        for row in rows:
            waveform = _window(row["path"], FRAMES)
            latent = model.encoder(waveform)[..., :FRAMES]
            _trace_one(model.quantizer, latent, sums, squares, norms, errors, nearest, second)
            total += FRAMES
    books = []
    for book in range(CODEBOOKS):
        mean = sums[book] / total
        second_moment = squares[book] / total
        variance = float(second_moment - mean.pow(2).sum())
        books.append({
            "codebook": book,
            "residual_mean_abs": float(mean.abs().mean()),
            "residual_std": math.sqrt(max(variance, 0.0) / LATENT),
            "residual_l2_mean": float(sum(norms[book]) / len(norms[book])),
            "residual_l2_p50": _percentile(norms[book], 0.5),
            "quantization_error_l2_mean": float(sum(errors[book]) / len(errors[book])),
            "nearest_entry_distance_mean": float(sum(nearest[book]) / len(nearest[book])),
            "second_nearest_distance_mean": float(sum(second[book]) / len(second[book])),
        })
    return {"frames_per_clip": FRAMES, "clips": len(rows), "codebooks": books}


def _trace_one(quantizer, latent, sums, squares, norms, errors, nearest, second) -> None:
    residual = latent
    for book, embedding in enumerate(quantizer.codebooks):
        flat = residual.transpose(1, 2).reshape(-1, LATENT)
        distance = _distances(flat, embedding.weight)
        order = distance.topk(k=2, largest=False).values
        index = distance.argmin(dim=1)
        chosen = embedding.weight[index]
        sums[book] += flat.sum(dim=0)
        squares[book] += flat.pow(2).sum()
        norms[book].extend(flat.norm(dim=1).tolist())
        errors[book].extend((flat - chosen).norm(dim=1).tolist())
        nearest[book].extend(order[:, 0].tolist())
        second[book].extend(order[:, 1].tolist())
        residual = residual - chosen.transpose(0, 1).view_as(residual) if False else residual - chosen.transpose(1, 0).view(latent.shape[0], LATENT, latent.shape[-1])


def _embeddings(model, assignments: dict) -> dict:
    books = []
    for book, embedding in enumerate(model.quantizer.codebooks):
        weight = embedding.weight.detach()
        norms = weight.norm(dim=1)
        used = {int(code) for code in assignments["counts"][book]}
        used_index = torch.tensor(sorted(used), dtype=torch.long) if used else torch.zeros(0, dtype=torch.long)
        dead_mask = torch.ones(CODEBOOK_SIZE, dtype=torch.bool)
        if used_index.numel():
            dead_mask[used_index] = False
        sample = weight[:256]
        pairwise = torch.cdist(sample, sample)
        pairwise.fill_diagonal_(float("inf"))
        books.append({
            "codebook": book,
            "norm_min": float(norms.min()),
            "norm_median": float(norms.median()),
            "norm_mean": float(norms.mean()),
            "norm_max": float(norms.max()),
            "used_norm_median": float(norms[used_index].median()) if used_index.numel() else None,
            "dead_norm_median": float(norms[dead_mask].median()) if dead_mask.any() else None,
            "entries_with_norm_above_0_05": int((norms > 0.05).sum()),
            "entries_with_norm_below_0_01": int((norms < 0.01).sum()),
            "sample_nearest_other_median": float(pairwise.min(dim=1).values.median()),
        })
    return {"initialization": "uniform(-1/1024, 1/1024)", "codebooks": books}


def _reconstruction(model, rows: list[dict]) -> dict:
    totals = {language: [] for language in ("hindi", "english")}
    with torch.inference_mode():
        for row in rows:
            waveform = _window(row["path"], FRAMES)
            prediction, penalty = model(waveform)
            reference = waveform[0, 0, : prediction.shape[-1]]
            reconstruction = prediction[0, 0]
            totals[row["language"]].append({
                "reference_std": float(reference.std()),
                "reconstruction_std": float(reconstruction.std()),
                "reconstruction_peak": float(reconstruction.abs().max()),
                "waveform_l1": float((reconstruction - reference).abs().mean()),
                "correlation": _correlation(reference, reconstruction),
                "vq_loss": float(penalty),
            })
    return {language: _average(items) for language, items in totals.items()}


def _gradients(model, rows: list[dict]) -> dict:
    probes = []
    for language in ("hindi", "english"):
        probes.extend([row for row in rows if row["language"] == language][:2])
    records = []
    model.train()
    for row in probes:
        waveform = _window(row["path"], FRAMES)
        records.append({"language": row["language"], **_one_gradient(model, waveform)})
    model.eval()
    return {"batches": len(records), "optimizer_step_applied": False, "records": records, "summary": _gradient_summary(records)}


def _one_gradient(model, waveform: torch.Tensor) -> dict:
    model.zero_grad(set_to_none=True)
    prediction, _penalty = model(waveform)
    reference = waveform[..., : prediction.shape[-1]]
    reconstruction = F.l1_loss(prediction, reference)
    reconstruction.backward()
    reconstruction_grads = _grad_snapshot(model)
    model.zero_grad(set_to_none=True)
    latent = model.encoder(waveform)[..., :FRAMES]
    codebook, commitment = _split_vq(model.quantizer, latent)
    codebook.backward(retain_graph=True)
    codebook_grads = _grad_snapshot(model)
    model.zero_grad(set_to_none=True)
    commitment.backward()
    commitment_grads = _grad_snapshot(model)
    model.zero_grad(set_to_none=True)
    return {
        "reconstruction_loss": float(reconstruction.detach()),
        "codebook_loss": float(codebook.detach()),
        "commitment_loss": float(commitment.detach()),
        "reconstruction_gradients": reconstruction_grads,
        "codebook_gradients": codebook_grads,
        "commitment_gradients": commitment_grads,
    }


def _split_vq(quantizer, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    residual = latent
    codebook = latent.new_zeros(())
    commitment = latent.new_zeros(())
    for book in quantizer.codebooks:
        flat = residual.transpose(1, 2).reshape(-1, LATENT)
        distance = _distances(flat, book.weight)
        index = distance.argmin(dim=1)
        chosen = book(index).view(latent.shape[0], latent.shape[-1], LATENT).transpose(1, 2)
        codebook = codebook + F.mse_loss(chosen, residual.detach())
        commitment = commitment + 0.25 * F.mse_loss(residual, chosen.detach())
        residual = residual - chosen.detach()
    return codebook, commitment


def _grad_snapshot(model) -> dict:
    encoder = _parameter_norm(model.encoder.parameters())
    books = []
    for book, embedding in enumerate(model.quantizer.codebooks):
        gradient = embedding.weight.grad
        if gradient is None:
            books.append({"codebook": book, "grad_norm": 0.0, "rows_with_gradient": 0})
            continue
        rows = gradient.norm(dim=1) > 0
        books.append({
            "codebook": book,
            "grad_norm": float(gradient.norm()),
            "rows_with_gradient": int(rows.sum()),
            "max_row_grad_norm": float(gradient.norm(dim=1).max()),
        })
    return {"encoder_grad_norm": encoder, "codebooks": books}


def _replacement_competition(variant: dict, rows: list[dict]) -> dict:
    """Compare a copied residual with the incumbent code without writing either."""
    result = {}
    for name, path in CHECKPOINTS.items():
        payload = torch.load(path, map_location="cpu")
        model = build_codec(variant)
        model.load_state_dict(payload["model"])
        del payload
        model.eval()
        hindi = [row for row in rows if row["language"] == "hindi"]
        first = _window(hindi[0]["path"], FRAMES)
        second = _window(hindi[len(hindi) // 2]["path"], FRAMES)
        with torch.inference_mode():
            source = model.encoder(first)[..., :FRAMES]
            target = model.encoder(second)[..., :FRAMES]
            result[name] = _compete(model.quantizer, source, target)
        del model
    return {
        "method": "A residual from one training clip is compared with the incumbent nearest code on another clip. No row is written.",
        "checkpoints": result,
    }


def _compete(quantizer, source: torch.Tensor, target: torch.Tensor) -> list[dict]:
    books = []
    residual_source = source
    residual_target = target
    for book, embedding in enumerate(quantizer.codebooks):
        source_flat = residual_source.transpose(1, 2).reshape(-1, LATENT)
        target_flat = residual_target.transpose(1, 2).reshape(-1, LATENT)
        copied = source_flat[0]
        target_distance = _distances(target_flat, embedding.weight)
        incumbent = target_distance.argmin(dim=1)
        incumbent_distance = target_distance.gather(1, incumbent.view(-1, 1)).squeeze(1).clamp(min=0).sqrt()
        copied_distance = (target_flat - copied).norm(dim=1)
        chosen = embedding.weight[incumbent]
        books.append({
            "codebook": book,
            "copied_vector_equals_stage_residual": True,
            "incumbent_norm_mean": float(chosen.norm(dim=1).mean()),
            "copied_residual_norm": float(copied.norm()),
            "next_clip_frames": int(target_flat.shape[0]),
            "frames_where_copy_is_closer": int((copied_distance < incumbent_distance).sum()),
            "mean_distance_to_incumbent": float(incumbent_distance.mean()),
            "mean_distance_to_copied_residual": float(copied_distance.mean()),
        })
        residual_source = residual_source - embedding.weight[ _distances(source_flat, embedding.weight).argmin(dim=1) ].transpose(1, 0).view_as(residual_source)
        residual_target = residual_target - chosen.transpose(1, 0).view_as(residual_target)
    return books


def _adam_rows(model, optimizer_state) -> dict | None:
    if not optimizer_state:
        return None
    names = [name for name, _parameter in model.named_parameters()]
    rows = {}
    for index, name in enumerate(names):
        if "quantizer.codebooks" not in name:
            continue
        moment = optimizer_state["state"][index]["exp_avg"]
        active = moment.norm(dim=1) > 0
        rows[name] = {"rows_with_nonzero_adam_moment": int(active.sum()), "moment_norm": float(moment.norm())}
    return rows


def _distances(flat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return flat.pow(2).sum(1, keepdim=True) - 2 * flat @ weight.t() + weight.pow(2).sum(1)


def _parameter_norm(parameters) -> float:
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(parameter.grad.detach().pow(2).sum())
    return math.sqrt(total)


def _window(path: Path, frames: int) -> torch.Tensor:
    with wave.open(str(path), "rb") as handle:
        raw = handle.readframes(HOP * frames)
    samples = torch.frombuffer(bytearray(raw), dtype=torch.int16).float().div(32768)
    need = HOP * frames
    if samples.numel() < need:
        samples = F.pad(samples, (0, need - samples.numel()))
    return samples[:need].view(1, 1, need)


def _correlation(reference: torch.Tensor, reconstruction: torch.Tensor) -> float:
    left = reference - reference.mean()
    right = reconstruction - reconstruction.mean()
    denominator = float(left.norm() * right.norm())
    if denominator == 0:
        return 0.0
    return float(torch.dot(left, right) / denominator)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))]


def _average(items: list[dict]) -> dict:
    keys = items[0]
    return {key: sum(item[key] for item in items) / len(items) for key in keys} | {"clips": len(items)}


def _gradient_summary(records: list[dict]) -> dict:
    def mean(path):
        values = []
        for record in records:
            cursor = record
            for key in path:
                cursor = cursor[key]
            values.append(cursor)
        return sum(values) / len(values)
    return {
        "reconstruction_encoder_grad_norm": mean(("reconstruction_gradients", "encoder_grad_norm")),
        "codebook_encoder_grad_norm": mean(("codebook_gradients", "encoder_grad_norm")),
        "commitment_encoder_grad_norm": mean(("commitment_gradients", "encoder_grad_norm")),
        "reconstruction_codebook0_rows": mean(("reconstruction_gradients", "codebooks", 0, "rows_with_gradient")),
        "codebook_loss_codebook0_rows": mean(("codebook_gradients", "codebooks", 0, "rows_with_gradient")),
        "commitment_codebook0_rows": mean(("commitment_gradients", "codebooks", 0, "rows_with_gradient")),
    }


def _write(measured: dict, competition: dict, hashes: dict) -> None:
    reports = ROOT / "reports"
    common = {
        "checkpoints_unchanged": True,
        "training_performed": False,
        "hashes": hashes,
        "precision": "float32",
        "mixed_precision": False,
        "gradient_clipping": None,
        "optimizer": {"name": "adam", "learning_rate": 1e-4, "betas": [0.9, 0.999], "weight_decay": 0.0},
        "quantizer": {
            "type": "residual vector quantization",
            "embedding_update": "gradient",
            "ema": None,
            "codebooks": CODEBOOKS,
            "entries_per_codebook": CODEBOOK_SIZE,
            "embedding_dimension": LATENT,
            "encoder_output": "[batch, 128, frames]",
            "initialization": "uniform(-1/1024, 1/1024)",
            "distance": "squared Euclidean, argmin",
            "straight_through": "latent + (quantized - latent).detach()",
            "codebook_loss": "mse(chosen, residual.detach())",
            "commitment_loss": "0.25 * mse(residual, chosen.detach())",
        },
    }
    assignment = {}
    residual = {}
    gradient = {}
    for name, item in measured.items():
        assignment[name] = {"codebooks": [{key: value for key, value in book.items()} for book in item["assignment"]["codebooks"]], "embeddings": item["embeddings"], "reconstruction": item["reconstruction"], "adam_rows_with_moment": item["adam_rows_with_moment"]}
        residual[name] = item["residuals"]
        gradient[name] = {"summary": item["gradients"]["summary"], "records": item["gradients"]["records"]}
    (reports / "md003c3_rvq_diagnostics.json").write_text(json.dumps({"competition": competition, **common, "models": assignment}, indent=2) + "\n", encoding="utf-8")
    (reports / "md003c3_residual_diagnostics.json").write_text(json.dumps({**common, "models": residual}, indent=2) + "\n", encoding="utf-8")
    (reports / "md003c3_gradient_diagnostics.json").write_text(json.dumps({**common, "models": gradient}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
