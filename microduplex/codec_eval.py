"""Objective metrics for an existing codec run.

Reported SNR is the unscaled, zero-lag ratio. Scale and lag figures are diagnostics.
A STOI value is recorded only when pystoi accepts the clip length.
"""

from __future__ import annotations

import warnings


STOI_MIN_SAMPLES = 24000


def snr_db(reference, reconstruction) -> float | None:
    reference = [float(value) for value in reference]
    reconstruction = [float(value) for value in reconstruction]
    noise = [recon - ref for ref, recon in zip(reference, reconstruction)]
    signal = sum(value * value for value in reference)
    error = sum(value * value for value in noise)
    if signal <= 0 or error <= 0:
        return None
    return 10.0 * _log10(signal / error)


def scale_audit(reference, reconstruction) -> dict:
    """Explain a negative SNR without replacing the reported value."""
    reference = [float(value) for value in reference]
    reconstruction = [float(value) for value in reconstruction]
    raw = snr_db(reference, reconstruction)
    denominator = sum(value * value for value in reconstruction)
    numerator = sum(left * right for left, right in zip(reference, reconstruction))
    scale = numerator / denominator if denominator > 0 else None
    scaled = None if scale is None else snr_db(reference, [value * scale for value in reconstruction])
    return {
        "reported_snr_db": raw,
        "reference_rms": _rms(reference),
        "reconstruction_rms": _rms(reconstruction),
        "reference_peak": max((abs(value) for value in reference), default=0.0),
        "reconstruction_peak": max((abs(value) for value in reconstruction), default=0.0),
        "optimal_scale": scale,
        "diagnostic_scaled_snr_db": scaled,
        "scale_applied_to_reported_snr": False,
    }


def best_lag(reference, reconstruction, limit: int = 160) -> dict:
    import numpy as np

    reference = np.asarray(reference, dtype=np.float64)
    reconstruction = np.asarray(reconstruction, dtype=np.float64)
    reference = reference - float(reference.mean()) if reference.size else reference
    reconstruction = reconstruction - float(reconstruction.mean()) if reconstruction.size else reconstruction
    chosen = 0
    correlation = _corr(reference, reconstruction)
    for lag in range(-limit, limit + 1):
        if lag == 0:
            continue
        if lag < 0:
            left, right = reference[-lag:], reconstruction[:lag]
        else:
            left, right = reference[:-lag], reconstruction[lag:]
        value = _corr(left, right)
        if value > correlation:
            correlation = value
            chosen = lag
    return {"best_lag_samples": chosen, "best_lag_correlation": correlation, "lag_applied_to_reported_snr": False}


def log_spectral_distance(reference, reconstruction) -> float:
    import numpy as np
    import torch

    window = torch.hann_window(1024)
    reference_t = torch.from_numpy(np.ascontiguousarray(reference, dtype=np.float32))
    reconstruction_t = torch.from_numpy(np.ascontiguousarray(reconstruction, dtype=np.float32))
    true_spec = torch.stft(reference_t, 1024, 256, window=window, return_complex=True).abs()
    pred_spec = torch.stft(reconstruction_t, 1024, 256, window=window, return_complex=True).abs()
    return float(torch.log(pred_spec.clamp(min=1e-5)).sub(torch.log(true_spec.clamp(min=1e-5))).pow(2).mean().sqrt())


def spectral_convergence(reference, reconstruction) -> float:
    import numpy as np
    import torch

    window = torch.hann_window(1024)
    reference_t = torch.from_numpy(np.ascontiguousarray(reference, dtype=np.float32))
    reconstruction_t = torch.from_numpy(np.ascontiguousarray(reconstruction, dtype=np.float32))
    true_spec = torch.stft(reference_t, 1024, 256, window=window, return_complex=True).abs()
    pred_spec = torch.stft(reconstruction_t, 1024, 256, window=window, return_complex=True).abs()
    numerator = torch.linalg.norm(true_spec - pred_spec)
    denominator = torch.linalg.norm(true_spec).clamp(min=1e-8)
    return float(numerator / denominator)


def waveform_l1(reference, reconstruction) -> float:
    pairs = list(zip(reference, reconstruction))
    return sum(abs(float(recon) - float(ref)) for ref, recon in pairs) / len(pairs)


def stoi_pair(reference, reconstruction, sample_rate: int) -> dict:
    """Return STOI only when pystoi has enough frames. A sentinel score is not a result."""
    if len(reference) != len(reconstruction):
        return {"status": "not_valid", "reason": "length_mismatch", "stoi": None, "estoi": None}
    if len(reference) < STOI_MIN_SAMPLES or sample_rate != 24000:
        return {
            "status": "not_valid",
            "reason": "pystoi needs at least 24000 samples at 24 kHz after its internal resample to 10 kHz",
            "stoi": None,
            "estoi": None,
            "implementation": "pystoi==0.4.1",
        }
    try:
        import numpy as np
        from pystoi import stoi
    except ImportError:
        return {"status": "not_valid", "reason": "pystoi is not importable", "stoi": None, "estoi": None}
    reference_array = np.asarray(reference, dtype=np.float64)
    reconstruction_array = np.asarray(reconstruction, dtype=np.float64)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        narrow = float(stoi(reference_array, reconstruction_array, sample_rate, extended=False))
        extended = float(stoi(reference_array, reconstruction_array, sample_rate, extended=True))
    if caught:
        return {
            "status": "not_valid",
            "reason": "pystoi warned that the clip does not have enough STFT frames",
            "stoi": None,
            "estoi": None,
            "implementation": "pystoi==0.4.1",
        }
    return {
        "status": "valid",
        "reason": "pystoi 0.4.1 resampled 24 kHz input to 10 kHz and returned a score without a short-frame warning",
        "stoi": narrow,
        "estoi": extended,
        "implementation": "pystoi==0.4.1",
    }


def _log10(value: float) -> float:
    import math
    return math.log10(value)


def _rms(values) -> float:
    count = len(values)
    if count == 0:
        return 0.0
    return (sum(float(value) * float(value) for value in values) / count) ** 0.5


def _corr(left, right) -> float:
    import numpy as np

    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.size == 0 or right.size == 0 or left.size != right.size:
        return -1.0
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom == 0:
        return 0.0
    return float(np.dot(left, right) / denom)


SCORE_HEADER = [
    "sample_id",
    "language",
    "presentation_label",
    "intelligibility",
    "naturalness",
    "pronunciation",
    "artefacts",
    "listener_id",
    "notes",
]


def write_listening_package(items: list[dict], directory, seed: int = 20261202) -> dict:
    """Write blinded copies. The manifest is the key and is not the score sheet."""
    import csv
    import random
    import shutil
    from pathlib import Path

    directory = Path(directory)
    audio = directory / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    manifest = []
    scores = []
    for item in items:
        labels = ["A", "B", "C"]
        rng.shuffle(labels)
        mapping = dict(zip(("c1", "c2", "c3"), labels))
        reference_name = f"{item['sample_id']}-reference.wav"
        shutil.copyfile(item["reference"], audio / reference_name)
        manifest.append({
            "sample_id": item["sample_id"],
            "language": item["language"],
            "presentation_label": "reference",
            "candidate": "reference",
            "path": str(audio / reference_name),
        })
        for candidate, label in mapping.items():
            name = f"{item['sample_id']}-{label}.wav"
            shutil.copyfile(item["reconstructions"][candidate], audio / name)
            manifest.append({
                "sample_id": item["sample_id"],
                "language": item["language"],
                "presentation_label": label,
                "candidate": candidate,
                "path": str(audio / name),
            })
            scores.append({
                "sample_id": item["sample_id"],
                "language": item["language"],
                "presentation_label": label,
                "intelligibility": "",
                "naturalness": "",
                "pronunciation": "",
                "artefacts": "",
                "listener_id": "",
                "notes": "",
            })
    _write_csv(directory / "manifest.csv", manifest)
    _write_csv(directory / "scores.csv", scores)
    return {"manifest_rows": len(manifest), "score_rows": len(scores), "score_header": SCORE_HEADER}


def _write_csv(path, rows: list[dict]) -> None:
    import csv

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
