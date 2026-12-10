"""Synthetic Candidate C feasibility run.

The baseline object is a separate module and never receives a gradient.
Real-data training stays denied. Signals here are tones and silence, not speech.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from microduplex.candidate_c_config import LANGUAGE_IDS, configuration_hash
from microduplex.dialogue_d1 import INIT_SEED
from microduplex.md011_experimental import CANDIDATE_C, ExperimentalDialogue
from microduplex.md023_integrity import weight_fingerprint
from microduplex.md028_authorization import assert_synthetic_experiment
from microduplex.train_forward import sequence_forward
from microduplex.training_engine import HYPERPARAMETERS
from microduplex.training_loss import synthetic_loss
from microduplex.training_targets import validate_tokens

SEED = 20261208
CONTEXT_FRAMES = 150
SAMPLE_RATE = 24000
HOP = 320
CODEBOOKS = 8
VOCAB = 1024
EXPERIMENT_DIR = Path("checkpoints/experiments/md028_candidate_c_synthetic")
TURN_SILENCE = 0
TURN_BACKCHANNEL = 1
TURN_HOLD = 2
TURN_TAKE = 3

# Simultaneous regions of a deterministic tone. Empty means silence.
# Each region is start frame, end frame, frequency Hz, amplitude.
PATTERNS = (
    {"name": "both_silence", "split": "train", "user": (), "companion": ()},
    {"name": "user_tone", "split": "train", "user": ((0, 150, 440.0, 0.05),), "companion": ()},
    {"name": "companion_tone", "split": "train", "user": (), "companion": ((0, 150, 440.0, 0.05),)},
    {"name": "both_tone", "split": "train", "user": ((0, 150, 440.0, 0.05),), "companion": ((0, 150, 330.0, 0.05),)},
    {"name": "user_then_companion", "split": "train", "user": ((0, 75, 440.0, 0.05),), "companion": ((75, 150, 330.0, 0.05),)},
    {"name": "staggered", "split": "train", "user": ((0, 50, 220.0, 0.05),), "companion": ((100, 150, 550.0, 0.05),)},
    {"name": "user_middle", "split": "train", "user": ((25, 125, 660.0, 0.08),), "companion": ()},
    {"name": "companion_late_user", "split": "train", "user": ((75, 150, 110.0, 0.05),), "companion": ((0, 150, 880.0, 0.05),)},
    {"name": "val_user_tone", "split": "validation", "user": ((0, 150, 330.0, 0.05),), "companion": ()},
    {"name": "val_companion_tone", "split": "validation", "user": (), "companion": ((0, 150, 330.0, 0.05),)},
    {"name": "val_both_tone", "split": "validation", "user": ((0, 150, 550.0, 0.05),), "companion": ((0, 150, 220.0, 0.05),)},
    {"name": "val_transition", "split": "validation", "user": ((0, 75, 500.0, 0.05),), "companion": ((75, 150, 200.0, 0.05),)},
)


def _tone(frames: int, start: int, end: int, frequency: float, amplitude: float) -> tuple[np.ndarray, np.ndarray]:
    samples = frames * HOP
    wave = np.zeros(samples, dtype=np.float32)
    active = np.zeros(frames, dtype=np.int64)
    begin = max(0, start) * HOP
    stop = min(frames, end) * HOP
    if stop <= begin:
        return wave, active
    time_axis = np.arange(begin, stop, dtype=np.float32)
    wave[begin:stop] = amplitude * np.sin(2.0 * np.pi * frequency * time_axis / SAMPLE_RATE)
    active[max(0, start) : min(frames, end)] = 1
    return wave, active


def render_pattern(spec: dict, frames: int = CONTEXT_FRAMES) -> dict:
    user = np.zeros(frames * HOP, dtype=np.float32)
    companion = np.zeros(frames * HOP, dtype=np.float32)
    user_activity = np.zeros(frames, dtype=np.int64)
    companion_activity = np.zeros(frames, dtype=np.int64)
    for start, end, frequency, amplitude in spec["user"]:
        wave, active = _tone(frames, start, end, frequency, amplitude)
        user += wave
        user_activity = np.maximum(user_activity, active)
    for start, end, frequency, amplitude in spec["companion"]:
        wave, active = _tone(frames, start, end, frequency, amplitude)
        companion += wave
        companion_activity = np.maximum(companion_activity, active)
    turn = np.full(frames, TURN_SILENCE, dtype=np.int64)
    both = (user_activity == 1) & (companion_activity == 1)
    user_only = (user_activity == 1) & (companion_activity == 0)
    companion_only = (user_activity == 0) & (companion_activity == 1)
    turn[both] = TURN_BACKCHANNEL
    turn[user_only] = TURN_TAKE
    turn[companion_only] = TURN_HOLD
    return {
        "name": spec["name"],
        "split": spec["split"],
        "user_wave": user,
        "companion_wave": companion,
        "user_activity": user_activity,
        "companion_activity": companion_activity,
        "turn": turn,
        "natural_speech": False,
        "language_claim": None,
    }


def encode_waveform(codec, samples: np.ndarray) -> torch.Tensor:
    wave = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).view(1, 1, -1)
    with torch.no_grad():
        encoded = codec.encode(wave)
    pieces = [codes[0].transpose(0, 1).contiguous() for codes, _scale in encoded]
    tokens = torch.cat(pieces, dim=0).to(dtype=torch.long)
    if tokens.ndim != 2 or tokens.shape[-1] != CODEBOOKS:
        raise RuntimeError(f"encoder returned {tuple(tokens.shape)}")
    return tokens


def _align(tokens: torch.Tensor, frames: int) -> tuple[torch.Tensor, dict]:
    actual = int(tokens.shape[0])
    kept = min(actual, frames)
    return tokens[:kept].contiguous(), {"encoder_frames": actual, "kept_frames": kept, "label_frames": frames}


def training_fields(companion_tokens: torch.Tensor) -> dict:
    """Inputs read by forward_loss. Language id 3 is the existing unspecified class."""
    companion_input = torch.zeros_like(companion_tokens)
    if int(companion_tokens.shape[0]) > 1:
        companion_input[1:] = companion_tokens[:-1]
    return {
        "companion_input": companion_input,
        "teacher_codes": companion_tokens.clone(),
        "language_id": int(LANGUAGE_IDS["unspecified"]),
    }


def build_example(codec, spec: dict, frames: int = CONTEXT_FRAMES) -> dict:
    rendered = render_pattern(spec, frames)
    user_tokens, user_align = _align(encode_waveform(codec, rendered["user_wave"]), frames)
    companion_tokens, companion_align = _align(encode_waveform(codec, rendered["companion_wave"]), frames)
    kept = min(user_tokens.shape[0], companion_tokens.shape[0])
    user_tokens = user_tokens[:kept]
    companion_tokens = companion_tokens[:kept]
    report = validate_tokens(user_tokens.view(1, kept, CODEBOOKS), samples=kept * HOP)
    companion_report = validate_tokens(companion_tokens.view(1, kept, CODEBOOKS), samples=kept * HOP)
    if not report["ok"] or not companion_report["ok"]:
        raise RuntimeError(f"token contract failed for {spec['name']}: {report['issues']} {companion_report['issues']}")
    fields = training_fields(companion_tokens)
    return {
        "name": spec["name"],
        "split": spec["split"],
        "user_tokens": user_tokens,
        "companion_tokens": companion_tokens,
        "companion_input": fields["companion_input"],
        "teacher_codes": fields["teacher_codes"],
        "user_activity": torch.from_numpy(rendered["user_activity"][:kept].copy()),
        "companion_activity": torch.from_numpy(rendered["companion_activity"][:kept].copy()),
        "turn": torch.from_numpy(rendered["turn"][:kept].copy()),
        "language_id": fields["language_id"],
        "alignment": {"user": user_align, "companion": companion_align, "kept_frames": kept},
        "natural_speech": False,
        "samples": kept * HOP,
    }


def tensor_sha256(value: torch.Tensor) -> str:
    """SHA-256 of the contiguous tensor bytes consumed by dataset_fingerprint()."""
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def dataset_fingerprint(examples: list[dict]) -> str:
    digest = hashlib.sha256()
    for example in examples:
        digest.update(example["name"].encode("utf-8"))
        digest.update(example["split"].encode("utf-8"))
        for key in ("user_tokens", "companion_tokens", "user_activity", "companion_activity", "turn"):
            digest.update(example[key].detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def generate_dataset(codec, frames: int = CONTEXT_FRAMES) -> dict:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    examples = [build_example(codec, spec, frames) for spec in PATTERNS]
    train = [item for item in examples if item["split"] == "train"]
    validation = [item for item in examples if item["split"] == "validation"]
    frames_total = sum(int(item["user_tokens"].shape[0]) for item in examples)
    labels = {
        "user_activity": _count([item["user_activity"] for item in examples]),
        "companion_activity": _count([item["companion_activity"] for item in examples]),
        "turn": _count([item["turn"] for item in examples]),
    }
    return {
        "examples": examples,
        "train": train,
        "validation": validation,
        "fingerprint": dataset_fingerprint(examples),
        "seed": SEED,
        "example_count": len(examples),
        "train_count": len(train),
        "validation_count": len(validation),
        "sample_rate": SAMPLE_RATE,
        "frames": frames_total,
        "timeline_seconds": frames_total / 75.0,
        "generated_channel_seconds": (frames_total * 2) / 75.0,
        "codebooks": CODEBOOKS,
        "vocab": VOCAB,
        "label_distribution": labels,
        "natural_speech": False,
        "language_claim": None,
        "limitation": "Tones and silence encoded by the frozen EnCodec checkpoint. Not Hindi, English, Hinglish, or conversation.",
    }


def _count(rows: list[torch.Tensor]) -> dict:
    values = torch.cat([row.reshape(-1) for row in rows])
    keys = sorted({int(value) for value in values.tolist()})
    return {str(key): int((values == key).sum().item()) for key in keys}


def new_candidate() -> ExperimentalDialogue:
    model = ExperimentalDialogue(CANDIDATE_C)
    model.reset_deterministic(INIT_SEED)
    if model.parameter_count() != 3_982_720 or model.shape.name != "c_compact":
        raise RuntimeError("the experimental module is not Candidate C")
    return model


def _batch(example: dict, device: torch.device) -> dict:
    frames = int(example["user_tokens"].shape[0])
    language = torch.full((1, frames), int(example["language_id"]), dtype=torch.long, device=device)
    mask = torch.ones(1, frames, dtype=torch.bool, device=device)
    code_mask = torch.ones(1, frames, CODEBOOKS, dtype=torch.bool, device=device)
    return {
        "user": example["user_tokens"].view(1, frames, CODEBOOKS).to(device),
        "companion": example["companion_input"].view(1, frames, CODEBOOKS).to(device),
        "teacher": example["teacher_codes"].view(1, frames, CODEBOOKS).to(device),
        "language": language,
        "code_mask": code_mask,
        "user_activity": example["user_activity"].view(1, frames).to(device),
        "companion_activity": example["companion_activity"].view(1, frames).to(device),
        "turn": example["turn"].view(1, frames).to(device),
        "frame_mask": mask,
    }


def forward_loss(model: ExperimentalDialogue, example: dict, device: torch.device) -> dict:
    batch = _batch(example, device)
    output = sequence_forward(model, batch["user"], batch["companion"], batch["language"], batch["teacher"])
    losses = synthetic_loss(
        output["code_logits"],
        batch["teacher"],
        batch["code_mask"],
        output["user_activity"],
        batch["user_activity"],
        batch["frame_mask"],
        output["companion_activity"],
        batch["companion_activity"],
        batch["frame_mask"],
        output["turn_mode"],
        batch["turn"],
        batch["frame_mask"],
    )
    chosen = output["code_logits"].argmax(dim=-1)
    correct = chosen.eq(batch["teacher"]) & batch["code_mask"]
    losses["token_accuracy"] = float(correct.sum().item() / max(1, int(batch["code_mask"].sum().item())))
    losses["output"] = output
    return losses


def _term_means(losses: dict) -> dict:
    return {name: float(item["mean"]) for name, item in losses["terms"].items()}


def evaluate_split(model: ExperimentalDialogue, examples: list[dict], device: torch.device) -> dict:
    model.eval()
    rows = []
    with torch.no_grad():
        for example in examples:
            losses = forward_loss(model, example, device)
            rows.append(losses)
    return {
        "loss": float(sum(item["loss"].detach().item() for item in rows) / len(rows)),
        "token_accuracy": float(sum(item["token_accuracy"] for item in rows) / len(rows)),
        "terms": {
            name: float(sum(item["terms"][name]["mean"] for item in rows) / len(rows))
            for name in rows[0]["terms"]
        },
        "finite": all(bool(item["finite"]) for item in rows),
        "examples": len(rows),
    }


def assert_candidate_trainable(model: nn.Module) -> None:
    if type(model).__name__ == "DialogueD1":
        raise RuntimeError("d1 cannot be trained")
    if type(model).__name__ != "ExperimentalDialogue" or getattr(getattr(model, "shape", None), "name", None) != "c_compact":
        raise RuntimeError("synthetic steps accept only a Candidate C experimental copy")
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("Candidate C has no trainable parameters")


def build_synthetic_optimizer(model: nn.Module, root: Path) -> torch.optim.Optimizer:
    assert_synthetic_experiment(root)
    assert_candidate_trainable(model)
    return torch.optim.AdamW(
        model.parameters(),
        lr=HYPERPARAMETERS["learning_rate"],
        weight_decay=HYPERPARAMETERS["weight_decay"],
    )


def _trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _total_grad_norm(parameters: list[nn.Parameter]) -> torch.Tensor:
    squares = [parameter.grad.detach().float().pow(2).sum() for parameter in parameters]
    return torch.sqrt(torch.stack(squares).sum())


def _rejected_step(reason: str) -> dict:
    return {
        "stepped": False,
        "grad_norm": None,
        "gradients_finite": False,
        "reason": reason,
        "real_training_executed": False,
    }


def guarded_optimizer_step(model: nn.Module, optimizer: torch.optim.Optimizer, max_norm: float) -> dict:
    """Step only when every trainable parameter has a finite gradient.

    Parameters with requires_grad False are frozen and are not part of this
    contract. There is no name-based allowlist for a trainable parameter that
    has no gradient. A rejection leaves model weights and optimizer state
    untouched and does not call optimizer.step(). Disposable models may use
    this directly. Candidate C still has to pass apply_synthetic_step, which
    checks authorization first.
    """
    trainable = _trainable_parameters(model)
    if not trainable or any(parameter.grad is None for parameter in trainable):
        return _rejected_step("missing_gradients")
    if any(not torch.isfinite(parameter.grad).all() for parameter in trainable):
        return _rejected_step("non_finite_gradient")
    grad_norm = _total_grad_norm(trainable)
    if not torch.isfinite(grad_norm):
        return _rejected_step("non_finite_gradient_norm")
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {
        "stepped": True,
        "grad_norm": float(grad_norm),
        "gradients_finite": True,
        "reason": None,
        "real_training_executed": False,
    }


def apply_synthetic_step(model: nn.Module, optimizer: torch.optim.Optimizer, root: Path) -> dict:
    """One synthetic step. Non-finite gradients are refused before optimizer.step()."""
    assert_synthetic_experiment(root)
    assert_candidate_trainable(model)
    result = guarded_optimizer_step(model, optimizer, HYPERPARAMETERS["grad_clip"])
    result["learning_rate"] = HYPERPARAMETERS["learning_rate"]
    return result


def experiment_path(root: Path, name: str) -> Path:
    directory = (Path(root) / EXPERIMENT_DIR).resolve()
    path = (directory / name).resolve()
    if directory != path.parent:
        raise RuntimeError("experimental checkpoints stay in the md028 directory")
    return path


def save_experiment(root: Path, model: ExperimentalDialogue, metadata: dict, name: str = "checkpoint.pt") -> dict:
    assert_candidate_trainable(model)
    path = experiment_path(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = weight_fingerprint(model)
    payload = {
        "format": "md028-synthetic-experiment-1",
        "synthetic": True,
        "real_data": False,
        "real_training_executed": False,
        "natural_speech": False,
        "language_competence": False,
        "architecture": "c_compact",
        "configuration_sha256": configuration_hash(),
        "state_sha256": fingerprint,
        "weights": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        **metadata,
    }
    torch.save(payload, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "file_sha256": digest, "state_sha256": fingerprint, "file_bytes": path.stat().st_size}


def load_experiment(root: Path, name: str = "checkpoint.pt") -> tuple[ExperimentalDialogue, dict]:
    path = experiment_path(root, name)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("synthetic") is not True or payload.get("real_training_executed") is not False:
        raise RuntimeError("refusing a checkpoint that is not a synthetic experiment")
    if payload.get("architecture") != "c_compact":
        raise RuntimeError("architecture mismatch")
    model = new_candidate()
    model.load_state_dict(payload["weights"])
    if weight_fingerprint(model) != payload.get("state_sha256"):
        raise RuntimeError("reloaded fingerprint does not match the checkpoint")
    return model, {key: value for key, value in payload.items() if key != "weights"}


def max_logit_gap(left: ExperimentalDialogue, right: ExperimentalDialogue, example: dict, device: torch.device) -> float:
    left.eval()
    right.eval()
    with torch.no_grad():
        first = forward_loss(left, example, device)["output"]["code_logits"]
        second = forward_loss(right, example, device)["output"]["code_logits"]
    return float((first - second).abs().max().item())


def parameter_delta(before: dict, model: nn.Module) -> float:
    gap = 0.0
    for name, tensor in model.state_dict().items():
        gap = max(gap, float((tensor.detach().cpu() - before[name]).abs().max().item()))
    return gap
