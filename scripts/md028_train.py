"""MD-028 synthetic Candidate C run. No downloads, no participant audio, no real-data gate change."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT))

from microduplex.candidate_c_config import configuration_hash  # noqa: E402
from microduplex.live_pipeline import load_frozen_codec, require_frozen_encodec_checkpoint  # noqa: E402
from microduplex.md011_experimental import package_bytes, weight_bytes  # noqa: E402
from microduplex.md020_candidate import UntrainedCandidate  # noqa: E402
from microduplex.md023_infer import BlockCacheStep  # noqa: E402
from microduplex.md023_integrity import frozen_report, weight_fingerprint  # noqa: E402
from microduplex.md023_pipeline import current_cpu_percent, current_rss_bytes  # noqa: E402
from microduplex.md028_authorization import governance  # noqa: E402
from microduplex.md028_experiment import (  # noqa: E402
    CONTEXT_FRAMES,
    HYPERPARAMETERS,
    SEED,
    apply_synthetic_step,
    build_synthetic_optimizer,
    evaluate_split,
    forward_loss,
    generate_dataset,
    load_experiment,
    max_logit_gap,
    new_candidate,
    parameter_delta,
    save_experiment,
)
from microduplex.training_gate import evaluate  # noqa: E402

REPORT = ROOT / "reports" / "md028_training_results.json"


def _machine() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "hw.model"], text=True).strip()
    except (subprocess.CalledProcessError, OSError):
        return platform.machine()


def _save(payload: dict) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _clone_state(model) -> dict:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _train(model, optimizer, examples, steps: int, device, rss_start: int | None) -> dict:
    rows = []
    cpus = []
    rss_peak = rss_start
    started = time.perf_counter()
    aborted = None
    for index in range(steps):
        example = examples[index % len(examples)]
        model.train()
        losses = forward_loss(model, example, device)
        value = losses["loss"]
        if not bool(torch.isfinite(value.detach()).item()):
            aborted = "non_finite_loss"
            break
        value.backward()
        nonzero = any(parameter.grad is not None and float(parameter.grad.detach().abs().sum().item()) > 0 for parameter in model.parameters())
        stepped = apply_synthetic_step(model, optimizer, ROOT)
        if not stepped["stepped"] or not stepped["gradients_finite"]:
            aborted = stepped.get("reason") or "non_finite_gradient"
            break
        rss = current_rss_bytes()
        if rss is not None:
            rss_peak = rss if rss_peak is None else max(rss_peak, rss)
            if rss_start is not None and rss - rss_start > 400_000_000:
                aborted = "rss grew by more than 400 MB"
                break
        cpu = current_cpu_percent()
        if cpu is not None:
            cpus.append(cpu)
        rows.append(
            {
                "step": index + 1,
                "example": example["name"],
                "loss": float(value.detach().item()),
                "token_accuracy": losses["token_accuracy"],
                "terms": {name: float(item["mean"]) for name, item in losses["terms"].items()},
                "grad_norm": stepped["grad_norm"],
                "nonzero_gradient": nonzero,
                "finite": True,
            }
        )
    elapsed = time.perf_counter() - started
    completed = len(rows)
    return {
        "completed_steps": completed,
        "aborted": aborted,
        "seconds": elapsed,
        "steps_per_second": None if elapsed <= 0 else completed / elapsed,
        "rows": rows,
        "rss_peak": rss_peak,
        "cpu_samples": cpus,
        "cpu_percent": {
            "n": len(cpus),
            "p50": sorted(cpus)[len(cpus) // 2] if cpus else None,
            "max": max(cpus) if cpus else None,
            "samples_are_milliseconds": False,
        },
    }


def _streaming_gap(model, reloaded, example) -> dict:
    user = example["user_tokens"]
    left = BlockCacheStep(model, max_context=min(32, int(user.shape[0])), language_id=3)
    right = BlockCacheStep(reloaded, max_context=min(32, int(user.shape[0])), language_id=3)
    gaps = []
    for frame in user[:4]:
        a = left.step(frame)["codes"]
        b = right.step(frame)["codes"]
        gaps.append(float((a - b).abs().max().item()) if a.shape == b.shape else None)
    return {"frames": len(gaps), "max_abs": None if not gaps else max(item for item in gaps if item is not None)}


def _tests() -> dict:
    started = time.perf_counter()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    return {
        "ran": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "passed": result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped),
        "seconds": time.perf_counter() - started,
        "failure_names": [item[0].id() for item in result.failures],
        "error_names": [item[0].id() for item in result.errors],
    }


def _verdict(payload: dict) -> str:
    train = payload.get("evaluation", {}).get("train", {})
    validation = payload.get("evaluation", {}).get("validation", {})
    reload = payload.get("reload", {})
    if payload.get("blocker"):
        return "TRAINING_BLOCKED_BY_IMPLEMENTATION"
    if not payload.get("run"):
        return "EXPERIMENT_INCOMPLETE"
    run = payload["run"]
    if run.get("aborted") or run["completed_steps"] < 1:
        return "SYNTHETIC_TRAINING_FAILED"
    train_down = train.get("final_loss") is not None and train.get("initial_loss") is not None and train["final_loss"] < train["initial_loss"]
    val_down = (
        validation.get("final_loss") is not None
        and validation.get("initial_loss") is not None
        and validation["final_loss"] < validation["initial_loss"]
    )
    reloaded = reload.get("equivalent") is True and payload.get("baseline_unchanged") is True
    if train_down and val_down and reloaded and run["completed_steps"] >= 50:
        return "SYNTHETIC_TRAINING_SUCCESSFUL"
    if train_down and reloaded:
        return "SYNTHETIC_TRAINING_PARTIALLY_SUCCESSFUL"
    if run["completed_steps"] >= 1 and payload.get("baseline_unchanged") is True:
        return "SYNTHETIC_TRAINING_FAILED"
    return "EXPERIMENT_INCOMPLETE"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe-steps", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--frames", type=int, default=CONTEXT_FRAMES)
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()
    require_frozen_encodec_checkpoint()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    device = torch.device("cpu")
    payload = {
        "milestone": "MD-028",
        "stamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": _machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": "cpu",
        "precision": "float32",
        "mps_used": False,
        "seed": SEED,
        "context_frames": args.frames,
        "batch_size": 1,
        "learning_rate": HYPERPARAMETERS["learning_rate"],
        "weight_decay": HYPERPARAMETERS["weight_decay"],
        "grad_clip": HYPERPARAMETERS["grad_clip"],
        "configuration_sha256": configuration_hash(),
        "governance_before": governance(ROOT, synthetic_training_executed=False),
        "integrity_before": frozen_report(),
        "natural_speech": False,
        "language_competence": False,
        "full_duplex_conversation": False,
    }
    if payload["configuration_sha256"] != "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220":
        payload["blocker"] = "Candidate C configuration hash changed"
        payload["verdict"] = "EXPERIMENT_INCOMPLETE"
        _save(payload)
        raise SystemExit(payload["blocker"])
    baseline = new_candidate()
    experiment = new_candidate()
    experiment.load_state_dict(baseline.state_dict())
    baseline_fingerprint = weight_fingerprint(baseline)
    payload["baseline_fingerprint"] = baseline_fingerprint
    payload["baseline_parameters"] = baseline.parameter_count()
    packaged = package_bytes(weight_bytes(baseline))
    payload["package_before"] = packaged
    if baseline.parameter_count() != 3_982_720 or packaged["total_bytes"] != 109_102_409:
        payload["blocker"] = "baseline parameter count or package size changed"
        payload["verdict"] = "EXPERIMENT_INCOMPLETE"
        _save(payload)
        raise SystemExit(payload["blocker"])
    _save(payload)
    codec = load_frozen_codec()
    print("dataset", flush=True)
    dataset = generate_dataset(codec, args.frames)
    payload["dataset"] = {key: value for key, value in dataset.items() if key not in {"examples", "train", "validation"}}
    _save(payload)
    experiment.set_max_context(args.frames)
    print("initial evaluation", flush=True)
    initial_train = evaluate_split(experiment, dataset["train"], device)
    initial_val = evaluate_split(experiment, dataset["validation"], device)
    optimizer = build_synthetic_optimizer(experiment, ROOT)
    rss_start = current_rss_bytes()
    print("probe", args.probe_steps, flush=True)
    probe = _train(experiment, optimizer, dataset["train"], args.probe_steps, device, rss_start)
    continued = None
    if probe["aborted"] is None and probe["completed_steps"] == args.probe_steps and args.max_steps > args.probe_steps:
        print("continue", args.max_steps, flush=True)
        continued = _train(experiment, optimizer, dataset["train"], args.max_steps - args.probe_steps, device, rss_start)
    rows = probe["rows"] + ([] if continued is None else continued["rows"])
    if continued is not None:
        for index, row in enumerate(rows):
            row["step"] = index + 1
    completed = len(rows)
    seconds = probe["seconds"] + (0.0 if continued is None else continued["seconds"])
    aborted = probe["aborted"] if probe["aborted"] else (None if continued is None else continued["aborted"])
    rss_values = [value for value in (probe["rss_peak"], None if continued is None else continued["rss_peak"]) if value is not None]
    cpus = list(probe["cpu_samples"])
    if continued is not None:
        cpus.extend(continued["cpu_samples"])
    payload["run"] = {
        "requested_probe_steps": args.probe_steps,
        "requested_max_steps": args.max_steps,
        "completed_steps": completed,
        "aborted": aborted,
        "seconds": seconds,
        "steps_per_second": None if seconds <= 0 else completed / seconds,
        "optimizer_steps": completed,
        "rows": rows,
        "rss_start": rss_start,
        "rss_peak": max(rss_values) if rss_values else None,
        "cpu_percent": {
            "n": len(cpus),
            "p50": sorted(cpus)[len(cpus) // 2] if cpus else None,
            "max": max(cpus) if cpus else None,
            "samples_are_milliseconds": False,
        },
        "nan_or_inf": aborted in {"non_finite_loss", "non_finite_gradient"},
    }
    _save(payload)
    print("final evaluation", flush=True)
    final_train = evaluate_split(experiment, dataset["train"], device)
    final_val = evaluate_split(experiment, dataset["validation"], device)
    trained_fingerprint = weight_fingerprint(experiment)
    snapshot = _clone_state(baseline)
    payload["evaluation"] = {
        "train": {"initial_loss": initial_train["loss"], "final_loss": final_train["loss"], "initial": initial_train, "final": final_train},
        "validation": {"initial_loss": initial_val["loss"], "final_loss": final_val["loss"], "initial": initial_val, "final": final_val},
        "parameter_max_abs_from_baseline": parameter_delta(snapshot, experiment),
    }
    metadata = {
        "seed": SEED,
        "dataset_fingerprint": dataset["fingerprint"],
        "baseline_fingerprint": baseline_fingerprint,
        "optimizer_steps": completed,
        "learning_rate": HYPERPARAMETERS["learning_rate"],
        "context_frames": args.frames,
    }
    saved = save_experiment(ROOT, experiment, metadata)
    reloaded, stored = load_experiment(ROOT)
    reloaded.set_max_context(args.frames)
    experiment.set_max_context(args.frames)
    gap = max_logit_gap(experiment, reloaded, dataset["validation"][0], device)
    streaming = _streaming_gap(experiment, reloaded, dataset["validation"][0])
    payload["reload"] = {
        "checkpoint": saved,
        "stored_state_sha256": stored.get("state_sha256"),
        "logit_max_abs": gap,
        "equivalent": gap == 0.0 or gap < 1e-5,
        "streaming_interface": streaming,
        "real_training_executed": False,
    }
    payload["trained_fingerprint"] = trained_fingerprint
    payload["baseline_fingerprint_after"] = weight_fingerprint(baseline)
    payload["baseline_unchanged"] = payload["baseline_fingerprint_after"] == baseline_fingerprint
    fresh = UntrainedCandidate()
    payload["default_candidate_unchanged"] = weight_fingerprint(fresh.model) == baseline_fingerprint and fresh.optimizer_steps == 0
    payload["package_after"] = package_bytes(weight_bytes(experiment))
    payload["checkpoint_storage_bytes"] = saved["file_bytes"]
    payload["integrity_after"] = frozen_report()
    payload["governance_after"] = governance(ROOT, synthetic_training_executed=completed > 0)
    payload["real_gate_after"] = evaluate(ROOT)["training_authorized"]
    payload["weights_differ_from_baseline"] = trained_fingerprint != baseline_fingerprint
    if not args.skip_tests:
        print("tests", flush=True)
        payload["tests"] = _tests()
    payload["verdict"] = _verdict(payload)
    _save(payload)
    print(payload["verdict"], flush=True)


if __name__ == "__main__":
    main()
