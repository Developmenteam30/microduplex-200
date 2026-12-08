"""One Candidate C forward and one backward. Weights are not stepped."""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import INIT_SEED
from microduplex.joint_loss import joint_loss
from microduplex.md011_experimental import CANDIDATE_C, ExperimentalDialogue
from microduplex.train_forward import sequence_forward


def _rss() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run_cell(device: str, length: int) -> dict:
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if device == "mps" and not torch.backends.mps.is_available():
        return {"device": device, "length": length, "status": "unavailable", "optimizer_step": False}
    torch.manual_seed(20261207)
    model = ExperimentalDialogue(CANDIDATE_C)
    model.reset_deterministic(INIT_SEED)
    model.train()
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    model.to(device)
    before = [parameter.detach().cpu().clone() for parameter in model.parameters()]
    rss_model = _rss()
    user = torch.randint(0, 1024, (1, length, 8), device=device)
    companion = torch.randint(0, 1024, (1, length, 8), device=device)
    teacher = torch.randint(0, 1024, (1, length, 8), device=device)
    language = torch.zeros(1, length, dtype=torch.long, device=device)
    code_mask = torch.ones(1, length, 8, dtype=torch.bool, device=device)
    frame_mask = torch.ones(1, length, dtype=torch.bool, device=device)
    user_target = torch.randint(0, 2, (1, length), device=device)
    companion_target = torch.randint(0, 2, (1, length), device=device)
    turn_target = torch.randint(0, 4, (1, length), device=device)
    if device == "mps":
        torch.mps.synchronize()
    started = time.perf_counter()
    outputs = sequence_forward(model, user, companion, language, teacher)
    if device == "mps":
        torch.mps.synchronize()
    forward_s = time.perf_counter() - started
    rss_forward = _rss()
    result = joint_loss(
        outputs["code_logits"],
        teacher,
        code_mask,
        outputs["user_activity"],
        user_target,
        frame_mask,
        outputs["companion_activity"],
        companion_target,
        frame_mask,
        outputs["turn_mode"],
        turn_target,
        frame_mask,
    )
    if device == "mps":
        torch.mps.synchronize()
    started = time.perf_counter()
    result["loss"].backward()
    if device == "mps":
        torch.mps.synchronize()
    backward_s = time.perf_counter() - started
    changed = 0
    grad_bytes = 0
    with torch.no_grad():
        for parameter, snapshot in zip(model.parameters(), before):
            if not torch.equal(parameter.detach().cpu(), snapshot):
                changed += 1
            if parameter.grad is not None:
                grad_bytes += parameter.grad.numel() * parameter.grad.element_size()
    allocated = int(torch.mps.current_allocated_memory()) if device == "mps" else None
    report = {
        "device": device,
        "length": length,
        "batch": 1,
        "threads": 4,
        "status": "measured",
        "source": "synthetic",
        "forward_seconds": forward_s,
        "backward_seconds": backward_s,
        "loss_finite": bool(torch.isfinite(result["loss"].detach()).item()),
        "parameters_changed": changed,
        "parameters_with_grad": sum(1 for parameter in model.parameters() if parameter.grad is not None),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "parameter_bytes": parameter_bytes,
        "gradient_bytes": grad_bytes,
        "adam_moment_bytes_estimate": parameter_bytes * 2,
        "optimizer_step": False,
        "rss_after_model_bytes": rss_model,
        "rss_after_forward_bytes": rss_forward,
        "rss_after_backward_bytes": _rss(),
        "mps_allocated_bytes": allocated,
        "hidden_shape": list(outputs["hidden"].shape),
        "code_logits_shape": list(outputs["code_logits"].shape),
        "machine": platform.machine(),
    }
    del outputs, result, model
    if device == "mps":
        torch.mps.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--length", type=int, required=True)
    args = parser.parse_args()
    try:
        report = run_cell(args.device, args.length)
    except RuntimeError as exc:
        report = {
            "device": args.device,
            "length": args.length,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "optimizer_step": False,
            "rss_after_backward_bytes": _rss(),
        }
    print(json.dumps(report))


if __name__ == "__main__":
    main()
