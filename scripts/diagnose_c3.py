"""Read-only diagnosis of the saved C3 checkpoint.

This script does not write the checkpoint.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.codec.model import HOP, build_codec  # noqa: E402
from microduplex.codec.size import CODEBOOK_SIZE, variant_table  # noqa: E402
from microduplex.fleurs_train import precheck  # noqa: E402


def main() -> int:
    checkpoint = ROOT / "checkpoints" / "md003b3" / "c3" / "best.pt"
    payload = torch.load(checkpoint, map_location="cpu")
    variant = next(row for row in variant_table() if row["id"] == "c3")
    model = build_codec(variant).eval()
    model.load_state_dict(payload["model"])
    rows = precheck(ROOT)["rows"]["validation"]
    chosen = []
    for language in ("hindi", "english"):
        pool = [row for row in rows if row["language"] == language]
        chosen.extend(pool[:16])
    latent_stats = {language: [] for language in ("hindi", "english")}
    recon_stats = {language: [] for language in ("hindi", "english")}
    counts = [Counter() for _ in range(4)]
    frame_changes = []
    with torch.inference_mode():
        for row in chosen:
            audio = _read(row["path"])[: HOP * 4]
            waveform = torch.from_numpy(audio).view(1, 1, -1)
            latent = model.encoder(waveform)[..., :4]
            quantized, indices, _loss = model.quantizer(latent)
            prediction, _penalty = model(waveform)
            reference = audio[: prediction.shape[-1]]
            reconstruction = prediction.squeeze().numpy()
            latent_stats[row["language"]].append({
                "latent_std": float(latent.std()),
                "latent_abs_mean": float(latent.abs().mean()),
                "quantized_std": float(quantized.std()),
                "quantized_abs_mean": float(quantized.abs().mean()),
                "relative_quantized_energy": float(quantized.pow(2).mean() / latent.pow(2).mean().clamp(min=1e-12)),
            })
            recon_stats[row["language"]].append({
                "reference_std": float(np.std(reference)),
                "reconstruction_std": float(np.std(reconstruction)),
                "correlation": _corr(reference, reconstruction),
            })
            for book in range(4):
                series = indices[0, book]
                counts[book].update(int(value) for value in series.tolist())
                if series.numel() > 1:
                    frame_changes.append(float((series[1:] != series[:-1]).float().mean()))
    books = []
    for book, counter in enumerate(counts):
        total = sum(counter.values())
        probabilities = [count / total for count in counter.values()]
        entropy = -sum(prob * math.log(prob) for prob in probabilities if prob > 0)
        books.append({
            "codebook": book,
            "used_codes": len(counter),
            "codebook_size": CODEBOOK_SIZE,
            "dead_code_fraction": 1 - len(counter) / CODEBOOK_SIZE,
            "entropy_nats": entropy,
            "perplexity": math.exp(entropy),
            "most_common_fraction": counter.most_common(1)[0][1] / total,
        })
    report = {
        "checkpoint": str(checkpoint.relative_to(ROOT)),
        "checkpoint_modified": False,
        "clips_per_language": 16,
        "frames": 4,
        "codebooks": books,
        "mean_frame_code_change_rate": sum(frame_changes) / len(frame_changes),
        "latent": {language: _mean_dict(items) for language, items in latent_stats.items()},
        "waveform": {language: _mean_dict(items) for language, items in recon_stats.items()},
        "codebook_weight_std": [
            float(book.weight.std()) for book in model.quantizer.codebooks
        ],
    }
    destination = ROOT / "reports" / "md003c1_diagnosis.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _read(path: Path) -> np.ndarray:
    import wave
    with wave.open(str(path), "rb") as handle:
        raw = handle.readframes(handle.getnframes())
    return np.ascontiguousarray(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)


def _corr(left: np.ndarray, right: np.ndarray) -> float:
    left = left - left.mean()
    right = right - right.mean()
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom == 0:
        return 0.0
    return float(np.dot(left, right) / denom)


def _mean_dict(items: list[dict]) -> dict:
    keys = items[0]
    return {key: sum(item[key] for item in items) / len(items) for key in keys}


if __name__ == "__main__":
    raise SystemExit(main())
