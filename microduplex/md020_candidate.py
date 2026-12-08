"""Untrained Candidate C session. Forward only. No optimizer step and no saved training claim."""

from __future__ import annotations

import time

import torch

from microduplex.candidate_c_config import configuration_hash
from microduplex.md011_experimental import CANDIDATE_C, ExperimentalDialogue, package_bytes, weight_bytes
from microduplex.train_forward import sequence_forward

LANGUAGES = {"hindi": 0, "english": 1, "hinglish": 2, "auto": 3}


class UntrainedCandidate:
    def __init__(self) -> None:
        self.model = ExperimentalDialogue(CANDIDATE_C)
        self.model.reset_deterministic()
        self.trained = False
        self.optimizer_steps = 0
        self.configuration_sha256 = configuration_hash()
        self.parameters = self.model.parameter_count()
        packaged = package_bytes(weight_bytes(self.model))
        self.package_bytes = packaged["total_bytes"]
        self.package_remaining_bytes = packaged["remaining_bytes"]

    def infer(self, frames: int, language: str = "hindi") -> dict:
        if self.optimizer_steps != 0:
            raise RuntimeError("optimizer steps are not permitted")
        if frames < 1:
            raise ValueError("frames")
        language_id = LANGUAGES[language]
        user = torch.zeros(1, frames, 8, dtype=torch.long)
        companion = torch.zeros(1, frames, 8, dtype=torch.long)
        teacher = torch.zeros(1, frames, 8, dtype=torch.long)
        language_ids = torch.full((1, frames), language_id, dtype=torch.long)
        started = time.perf_counter()
        with torch.no_grad():
            output = sequence_forward(self.model, user, companion, language_ids, teacher)
        elapsed = time.perf_counter() - started
        logits = output["code_logits"]
        chosen = torch.argmax(logits, dim=-1)
        counts = torch.bincount(chosen.reshape(-1), minlength=1024)
        used = int((counts > 0).sum())
        return {
            "trained": False,
            "natural_speech": False,
            "optimizer_steps": 0,
            "language": language,
            "language_id": language_id,
            "frames": frames,
            "forward_seconds": elapsed,
            "code_logits_shape": list(logits.shape),
            "codebooks": int(logits.shape[-2]),
            "vocab": int(logits.shape[-1]),
            "unique_argmax_ids": used,
            "argmax_repetition_share": float(counts.max() / counts.sum()),
            "evidence": "SYNTHETIC_TEST",
            "note": "Argmax over untrained logits is not speech and is not a language evaluation.",
        }

    def status(self) -> dict:
        return {
            "model": "c_compact",
            "trained": False,
            "production_ready": False,
            "configuration_sha256": self.configuration_sha256,
            "parameters": self.parameters,
            "package_bytes": self.package_bytes,
            "codec": "encodec_24khz_6kbps",
            "frame_rate_hz": 75,
            "optimizer_steps": self.optimizer_steps,
        }
