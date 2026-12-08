"""One forward and one backward at a fixed length. The weights are not stepped."""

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

from microduplex.dialogue_d1 import INIT_SEED, DialogueD1
from microduplex.joint_loss import joint_loss
from microduplex.train_forward import sequence_forward


def _rss() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run_cell(device: str, length: int) -> dict:
    if device == "mps" and not torch.backends.mps.is_available():
        return {"device": device, "length": length, "status": "unavailable"}
    torch.set_num_threads(8)
    torch.manual_seed(20261207)
    model = DialogueD1()
    model.reset_deterministic(INIT_SEED)
    model.train()
    model.to(device)
    before = [parameter.detach().cpu().clone() for parameter in model.parameters()]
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
    with torch.no_grad():
        for parameter, snapshot in zip(model.parameters(), before):
            if not torch.equal(parameter.detach().cpu(), snapshot):
                changed += 1
    grad_params = sum(1 for parameter in model.parameters() if parameter.grad is not None)
    allocated = None
    if device == "mps":
        allocated = int(torch.mps.current_allocated_memory())
    report = {
        "device": device,
        "length": length,
        "status": "measured",
        "source": "synthetic",
        "forward_seconds": forward_s,
        "backward_seconds": backward_s,
        "loss": float(result["loss"].detach().cpu()),
        "parameters_changed": changed,
        "parameters_with_grad": grad_params,
        "optimizer_step": False,
        "rss_bytes": _rss(),
        "mps_allocated_bytes": allocated,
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
            "rss_bytes": _rss(),
        }
    print(json.dumps(report))


if __name__ == "__main__":
    main()
