"""Experimental objectives for C3 intelligibility runs.

These functions do not change the codec architecture or its parameter caps.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def baseline_objective(prediction: torch.Tensor, target: torch.Tensor, vq_loss: torch.Tensor) -> torch.Tensor:
    """The MD-003 objective: waveform L1, one log-magnitude L1, and the quantizer loss."""
    trimmed = target[..., : prediction.shape[-1]]
    wave = F.l1_loss(prediction, trimmed)
    window = torch.hann_window(1024, device=prediction.device)
    pred_spec = torch.stft(prediction.squeeze(1), 1024, 256, window=window, return_complex=True).abs()
    true_spec = torch.stft(trimmed.squeeze(1), 1024, 256, window=window, return_complex=True).abs()
    spectral = F.l1_loss(torch.log(pred_spec.clamp(min=1e-5)), torch.log(true_spec.clamp(min=1e-5)))
    return wave + spectral + vq_loss


# A reference STFT frame is excluded from spectral convergence when its
# sum of squared magnitudes is below this value. The floor is above numerical
# silence and below a 0.01 RMS tone at the FFT sizes used here.
SILENT_FRAME_ENERGY = 1e-4

# Applied to the reference norm only after silent frames are removed.
# This is a denominator floor, not a cap on the loss.
SPECTRAL_NORM_EPSILON = 1e-2


def stable_spectral_convergence(true_spec: torch.Tensor, pred_spec: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Spectral convergence on frames that contain energy. Silent frames contribute nothing."""
    energy = true_spec.pow(2).sum(dim=-2)
    active = energy >= SILENT_FRAME_ENERGY
    silent_frames = int((~active).sum().item())
    active_frames = int(active.sum().item())
    if active_frames == 0:
        return true_spec.new_zeros(()), silent_frames, active_frames
    mask = active.to(dtype=true_spec.dtype).unsqueeze(-2)
    reference = true_spec * mask
    difference = (true_spec - pred_spec) * mask
    denominator = torch.linalg.norm(reference).clamp(min=SPECTRAL_NORM_EPSILON)
    return torch.linalg.norm(difference) / denominator, silent_frames, active_frames


def stable_spectral_objective(prediction: torch.Tensor, target: torch.Tensor, vq_loss: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """C3-B spectral objective with silent frames removed from spectral convergence."""
    trimmed = target[..., : prediction.shape[-1]]
    wave = F.l1_loss(prediction, trimmed)
    log_magnitude = prediction.new_zeros(())
    convergence = prediction.new_zeros(())
    silent_frames = 0
    active_frames = 0
    for n_fft, hop in ((512, 128), (1024, 256), (2048, 512)):
        window = torch.hann_window(n_fft, device=prediction.device)
        pred_spec = torch.stft(prediction.squeeze(1), n_fft, hop, window=window, return_complex=True).abs()
        true_spec = torch.stft(trimmed.squeeze(1), n_fft, hop, window=window, return_complex=True).abs()
        log_magnitude = log_magnitude + F.l1_loss(torch.log(pred_spec.clamp(min=1e-5)), torch.log(true_spec.clamp(min=1e-5)))
        term, silent, active = stable_spectral_convergence(true_spec, pred_spec)
        convergence = convergence + term
        silent_frames += silent
        active_frames += active
    loss = wave + (log_magnitude + convergence) / 3 + vq_loss
    stats = {
        "waveform_l1": float(wave.detach()),
        "log_magnitude": float(log_magnitude.detach()),
        "spectral_convergence": float(convergence.detach()),
        "silent_frames": silent_frames,
        "active_frames": active_frames,
    }
    return loss, stats


COMPONENT_NAMES = ("waveform_l1", "log_magnitude", "spectral_convergence")
GRADIENT_NORM_FLOOR = 1e-8
WEIGHT_CAP = 1e4


def reconstruction_balance_weights(encoder_grad_norms: dict) -> dict:
    """Choose coefficients from encoder gradient norms.

    Each weight is the geometric mean of the three norms divided by that
    component's norm. Loss values are not used. The result is not a fixed
    multiple of the spectral-convergence norm.
    """
    floors = {name: max(float(encoder_grad_norms[name]), GRADIENT_NORM_FLOOR) for name in COMPONENT_NAMES}
    target = math.exp(sum(math.log(floors[name]) for name in COMPONENT_NAMES) / len(COMPONENT_NAMES))
    raw = {name: target / floors[name] for name in COMPONENT_NAMES}
    capped = {name: raw[name] > WEIGHT_CAP for name in COMPONENT_NAMES}
    weights = {name: min(raw[name], WEIGHT_CAP) for name in COMPONENT_NAMES}
    return {
        "rule": "weight = geometric_mean(encoder gradient norms) / component encoder gradient norm",
        "schedule": "constant_after_initial_measurement",
        "target_encoder_grad_norm": target,
        "gradient_norm_floor": GRADIENT_NORM_FLOOR,
        "weight_cap": WEIGHT_CAP,
        "raw_weights": raw,
        "weights": weights,
        "weight_capped": capped,
        "loss_values_used": False,
    }


def reconstruction_components(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Unweighted waveform L1, summed log-magnitude, and summed stable spectral convergence."""
    trimmed = target[..., : prediction.shape[-1]]
    wave = F.l1_loss(prediction, trimmed)
    log_magnitude = prediction.new_zeros(())
    convergence = prediction.new_zeros(())
    silent_frames = 0
    active_frames = 0
    for n_fft, hop in ((512, 128), (1024, 256), (2048, 512)):
        window = torch.hann_window(n_fft, device=prediction.device)
        pred_spec = torch.stft(prediction.squeeze(1), n_fft, hop, window=window, return_complex=True).abs()
        true_spec = torch.stft(trimmed.squeeze(1), n_fft, hop, window=window, return_complex=True).abs()
        log_magnitude = log_magnitude + F.l1_loss(torch.log(pred_spec.clamp(min=1e-5)), torch.log(true_spec.clamp(min=1e-5)))
        term, silent, active = stable_spectral_convergence(true_spec, pred_spec)
        convergence = convergence + term
        silent_frames += silent
        active_frames += active
    return wave, log_magnitude, convergence, silent_frames, active_frames


def balanced_reconstruction_objective(prediction: torch.Tensor, target: torch.Tensor, weights: dict) -> tuple[torch.Tensor, dict]:
    """Weighted reconstruction loss. Spectral terms stay, at their measured gradient scale."""
    wave, log_magnitude, convergence, silent_frames, active_frames = reconstruction_components(prediction, target)
    loss = weights["waveform_l1"] * wave + weights["log_magnitude"] * log_magnitude + weights["spectral_convergence"] * convergence
    return loss, {
        "waveform_l1": float(wave.detach()),
        "log_magnitude": float(log_magnitude.detach()),
        "spectral_convergence": float(convergence.detach()),
        "weighted_waveform_l1": float((weights["waveform_l1"] * wave).detach()),
        "weighted_log_magnitude": float((weights["log_magnitude"] * log_magnitude).detach()),
        "weighted_spectral_convergence": float((weights["spectral_convergence"] * convergence).detach()),
        "silent_frames": silent_frames,
        "active_frames": active_frames,
    }


def spectral_objective(prediction: torch.Tensor, target: torch.Tensor, vq_loss: torch.Tensor) -> torch.Tensor:
    """Waveform L1 plus multi-resolution log-magnitude and spectral convergence."""
    trimmed = target[..., : prediction.shape[-1]]
    wave = F.l1_loss(prediction, trimmed)
    spectral = prediction.new_zeros(())
    for n_fft, hop in ((512, 128), (1024, 256), (2048, 512)):
        window = torch.hann_window(n_fft, device=prediction.device)
        pred_spec = torch.stft(prediction.squeeze(1), n_fft, hop, window=window, return_complex=True).abs()
        true_spec = torch.stft(trimmed.squeeze(1), n_fft, hop, window=window, return_complex=True).abs()
        spectral = spectral + F.l1_loss(torch.log(pred_spec.clamp(min=1e-5)), torch.log(true_spec.clamp(min=1e-5)))
        spectral = spectral + torch.linalg.norm(true_spec - pred_spec) / torch.linalg.norm(true_spec).clamp(min=1e-5)
    return wave + spectral / 3 + vq_loss
