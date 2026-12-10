"""Research-only synthetic Candidate C runs.

This module does not open the real-data gate and does not regenerate data.
The only dataset it loads is the canonical synthetic artifact.
"""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import torch

from microduplex.candidate_c_config import configuration_hash
from microduplex.canonical_dataset import CANONICAL_FINGERPRINT, CANONICAL_SHA256, load_training_source
from microduplex.dialogue_d1 import INIT_SEED, DialogueD1
from microduplex.md023_integrity import frozen_report, sha256_file, weight_fingerprint
from microduplex.md023_pipeline import current_rss_bytes
from microduplex.md028_authorization import SyntheticExperimentDenied, assert_synthetic_experiment
from microduplex.md028_experiment import (
    CONTEXT_FRAMES,
    SEED,
    apply_synthetic_step,
    assert_candidate_trainable,
    build_synthetic_optimizer,
    evaluate_split,
    forward_loss,
    max_logit_gap,
    new_candidate,
    parameter_delta,
)
from microduplex.training_engine import HYPERPARAMETERS
from microduplex.training_gate import evaluate

EXPERIMENT_ID = "md036_candidate_c_synthetic_windows_001"
RSS_STOP_BYTES = 3_000_000_000
FORMAT = "md036-synthetic-research-1"


class ResearchRunError(RuntimeError):
    """The research run cannot start or cannot continue."""


def load_experiment_config(path: Path) -> dict:
    source = Path(path)
    checked = _validate_mapping(json.loads(source.read_text(encoding="utf-8")))
    checked["config_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    return checked


def experiment_directory(root: Path, experiment_id: str) -> Path:
    if experiment_id != EXPERIMENT_ID or "/" in experiment_id or "\\" in experiment_id:
        raise ResearchRunError(f"refusing experiment id {experiment_id}")
    directory = (Path(root) / "experiments" / experiment_id).resolve()
    root_resolved = Path(root).resolve()
    if root_resolved not in directory.parents:
        raise ResearchRunError("experiment directory escaped the repository")
    return directory


def validate_canonical_dataset() -> dict:
    dataset = load_training_source("canonical")
    if dataset.get("source") != "canonical":
        raise ResearchRunError("canonical loader returned another source")
    if dataset.get("sha256") != CANONICAL_SHA256 or dataset.get("fingerprint") != CANONICAL_FINGERPRINT:
        raise ResearchRunError("canonical dataset hash or fingerprint does not match the frozen contract")
    return dataset


def validate_frozen_assets() -> dict:
    report = frozen_report()
    required = (
        "dialogue_d1_unchanged",
        "adapter_unchanged",
        "yaml_unchanged",
        "checkpoint_unchanged",
        "configuration_unchanged",
    )
    failed = [name for name in required if report.get(name) is not True]
    if failed or any(report.get("source_errors", {}).values()):
        raise ResearchRunError(f"frozen integrity failed: {failed or report.get('source_errors')}")
    if configuration_hash() != report["expected"]["configuration_sha256"]:
        raise ResearchRunError("Candidate C configuration fingerprint changed")
    return report


def preflight(root: Path) -> dict:
    try:
        authorization = assert_synthetic_experiment(root)
    except SyntheticExperimentDenied as exc:
        raise ResearchRunError(str(exc)) from exc
    gate = evaluate(root)
    if gate["decision"] != "DENY" or gate["training_authorized"] is not False:
        raise ResearchRunError("the real-data gate must stay DENY")
    return {
        "authorization": authorization,
        "gate": gate,
        "dataset": validate_canonical_dataset(),
        "integrity": validate_frozen_assets(),
    }


def isolated_copies() -> tuple[torch.nn.Module, torch.nn.Module]:
    baseline = new_candidate()
    experiment = new_candidate()
    experiment.load_state_dict(baseline.state_dict())
    for parameter in baseline.parameters():
        parameter.requires_grad_(False)
    assert_candidate_trainable(experiment)
    if type(baseline).__name__ == "DialogueD1":
        raise ResearchRunError("the baseline copy is d1")
    return baseline, experiment


def assert_optimizer_isolated(optimizer: torch.optim.Optimizer, baseline, experiment) -> None:
    baseline_ids = {id(parameter) for parameter in baseline.parameters()}
    experiment_ids = {id(parameter) for parameter in experiment.parameters() if parameter.requires_grad}
    optimizer_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    if not optimizer_ids or optimizer_ids & baseline_ids:
        raise ResearchRunError("optimizer parameters include the frozen baseline")
    if optimizer_ids != experiment_ids:
        raise ResearchRunError("optimizer parameters are not the experimental copy")
    try:
        assert_candidate_trainable(DialogueD1())
    except RuntimeError:
        return
    raise ResearchRunError("d1 was accepted as trainable")


def environment_record() -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "device": "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "threads": int(torch.get_num_threads()),
    }


def _metrics(losses: dict) -> dict:
    return {
        "loss": float(losses["loss"]),
        "token_accuracy": float(losses["token_accuracy"]),
        "terms": {name: float(value) for name, value in losses["terms"].items()},
        "finite": bool(losses["finite"]),
        "examples": int(losses["examples"]),
    }


def save_research_checkpoint(directory: Path, model, metadata: dict, name: str, optimizer=None) -> dict:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = (directory / name).resolve()
    if path.parent != directory.resolve():
        raise ResearchRunError("checkpoint name escaped the experiment directory")
    fingerprint = weight_fingerprint(model)
    payload = {
        "format": FORMAT,
        "experiment_id": EXPERIMENT_ID,
        "synthetic": True,
        "real_data": False,
        "real_training_executed": False,
        "natural_speech": False,
        "language_competence": False,
        "architecture": "c_compact",
        "configuration_sha256": configuration_hash(),
        "state_sha256": fingerprint,
        "weights": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "optimizer_state": None if optimizer is None else optimizer.state_dict(),
        **metadata,
    }
    torch.save(payload, path)
    return {
        "path": str(path),
        "file_sha256": sha256_file(path),
        "state_sha256": fingerprint,
        "file_bytes": path.stat().st_size,
    }


def load_research_checkpoint(path: Path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != FORMAT or payload.get("experiment_id") != EXPERIMENT_ID:
        raise ResearchRunError("checkpoint is not this research experiment")
    if payload.get("synthetic") is not True or payload.get("real_data") is not False:
        raise ResearchRunError("checkpoint is not a synthetic research run")
    if payload.get("real_training_executed") is not False or payload.get("natural_speech") is not False:
        raise ResearchRunError("checkpoint claims real training or natural speech")
    if payload.get("configuration_sha256") != configuration_hash():
        raise ResearchRunError("checkpoint configuration fingerprint does not match Candidate C")
    model = new_candidate()
    model.load_state_dict(payload["weights"])
    if weight_fingerprint(model) != payload.get("state_sha256"):
        raise ResearchRunError("reloaded fingerprint does not match the checkpoint")
    metadata = {key: value for key, value in payload.items() if key not in {"weights", "optimizer_state"}}
    return model, metadata, payload.get("optimizer_state")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_experiment(root: Path, config: dict, *, resume: bool = False) -> dict:
    """Run the configured synthetic steps. Refuses any dataset other than canonical."""
    root = Path(root)
    checked = _validate_mapping(dict(config))
    if torch.cuda.is_available():
        raise ResearchRunError("CUDA is available; this run refuses to start rather than select a GPU")
    torch.set_num_threads(int(checked["threads"]))
    torch.manual_seed(int(checked["seed"]))
    device = torch.device("cpu")
    directory = experiment_directory(root, checked["experiment_id"])
    final_path = directory / "checkpoint.pt"
    latest_path = directory / "latest.pt"
    if final_path.exists() and not resume:
        raise ResearchRunError(f"{final_path} already exists; this run will not overwrite it")
    if latest_path.exists() and not resume:
        raise ResearchRunError(f"{latest_path} already exists; pass resume to continue that run")
    started = time.perf_counter()
    evidence = preflight(root)
    dataset = evidence["dataset"]
    baseline, experiment = isolated_copies()
    experiment.set_max_context(int(checked["context_frames"]))
    initial_fingerprint = weight_fingerprint(baseline)
    if weight_fingerprint(experiment) != initial_fingerprint:
        raise ResearchRunError("the experimental copy does not match the frozen baseline initialization")
    initial_state = {key: value.detach().cpu().clone() for key, value in baseline.state_dict().items()}
    optimizer = build_synthetic_optimizer(experiment, root)
    assert_optimizer_isolated(optimizer, baseline, experiment)
    completed = 0
    if resume and latest_path.exists():
        restored, metadata, optimizer_state = load_research_checkpoint(latest_path)
        if metadata.get("dataset_fingerprint") != dataset["fingerprint"]:
            raise ResearchRunError("resume checkpoint was trained on a different dataset fingerprint")
        experiment.load_state_dict(restored.state_dict())
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
        completed = int(metadata.get("optimizer_steps") or 0)
        initial_fingerprint = metadata["initial_fingerprint"]
        initial_state = {key: value.clone() for key, value in metadata["initial_state"].items()}
    train_examples = dataset["train"]
    validation_examples = dataset["validation"]
    rows = []
    validations = []
    rss_peak = current_rss_bytes()
    target = int(checked["steps"])
    interval = int(checked["checkpoint_interval"])
    aborted = None

    def capture_validation(step: int) -> None:
        experiment.eval()
        validations.append({"step": step, "train": _metrics(evaluate_split(experiment, train_examples, device)), "validation": _metrics(evaluate_split(experiment, validation_examples, device))})

    if completed == 0:
        capture_validation(0)
    while completed < target:
        step_started = time.perf_counter()
        example = train_examples[completed % len(train_examples)]
        experiment.train()
        losses = forward_loss(experiment, example, device)
        value = losses["loss"]
        if not bool(torch.isfinite(value.detach()).item()):
            aborted = "non_finite_loss"
            break
        value.backward()
        stepped = apply_synthetic_step(experiment, optimizer, root)
        if not stepped["stepped"]:
            aborted = stepped.get("reason") or "step_rejected"
            break
        completed += 1
        rss = current_rss_bytes()
        if rss is not None:
            rss_peak = rss if rss_peak is None else max(rss_peak, rss)
            if rss > RSS_STOP_BYTES:
                aborted = "process rss exceeded 3 GB"
                break
        rows.append(
            {
                "step": completed,
                "example": example["name"],
                "loss": float(value.detach().item()),
                "token_accuracy": losses["token_accuracy"],
                "terms": {name: float(item["mean"]) for name, item in losses["terms"].items()},
                "grad_norm": stepped["grad_norm"],
                "seconds": time.perf_counter() - step_started,
            }
        )
        if completed % interval == 0 or completed == target:
            print(f"step {completed}", flush=True)
            capture_validation(completed)
            save_research_checkpoint(
                directory,
                experiment,
                _checkpoint_metadata(checked, dataset, initial_fingerprint, initial_state, completed, aborted),
                "latest.pt",
                optimizer,
            )
    elapsed = time.perf_counter() - started
    fingerprint = weight_fingerprint(experiment)
    saved = None
    reload_report = None
    if aborted is None and completed == target:
        saved = save_research_checkpoint(
            directory,
            experiment,
            _checkpoint_metadata(checked, dataset, initial_fingerprint, initial_state, completed, None),
            "checkpoint.pt",
            optimizer,
        )
        reloaded, stored, _optimizer_state = load_research_checkpoint(final_path)
        reloaded.set_max_context(int(checked["context_frames"]))
        experiment.set_max_context(int(checked["context_frames"]))
        gap = max_logit_gap(experiment, reloaded, validation_examples[0], device)
        reload_report = {
            "equivalent": gap == 0.0 or gap < 1e-5,
            "logit_max_abs": gap,
            "stored_state_sha256": stored.get("state_sha256"),
            "file_sha256": saved["file_sha256"],
        }
    integrity_after = frozen_report()
    gate_after = evaluate(root)
    payload = {
        "experiment_id": checked["experiment_id"],
        "completed_steps": completed,
        "aborted": aborted,
        "seconds": elapsed,
        "rows": rows,
        "evaluations": validations,
        "rss_peak": rss_peak,
        "environment": environment_record(),
        "dataset_sha256": dataset["sha256"],
        "dataset_fingerprint": dataset["fingerprint"],
        "configuration_sha256": configuration_hash(),
        "initial_fingerprint": initial_fingerprint,
        "trained_fingerprint": fingerprint,
        "parameter_max_abs_from_initial": parameter_delta(initial_state, experiment),
        "baseline_fingerprint_after": weight_fingerprint(baseline),
        "baseline_unchanged": weight_fingerprint(baseline) == initial_fingerprint if not resume else True,
        "checkpoint": saved,
        "reload": reload_report,
        "integrity_after": {
            "dialogue_d1_unchanged": integrity_after["dialogue_d1_unchanged"],
            "adapter_unchanged": integrity_after["adapter_unchanged"],
            "yaml_unchanged": integrity_after["yaml_unchanged"],
            "checkpoint_unchanged": integrity_after["checkpoint_unchanged"],
            "configuration_unchanged": integrity_after["configuration_unchanged"],
            "source_errors": integrity_after["source_errors"],
        },
        "gate_after": {"decision": gate_after["decision"], "training_authorized": gate_after["training_authorized"]},
        "natural_speech": False,
        "language_competence": False,
        "full_duplex_conversation": False,
        "real_training_executed": False,
    }
    if resume:
        payload["baseline_unchanged"] = weight_fingerprint(baseline) == weight_fingerprint(new_candidate())
    _write_json(directory / "run.json", payload)
    if aborted is not None or completed != target or reload_report is None or not reload_report["equivalent"]:
        raise ResearchRunError(aborted or "research run did not finish a verified checkpoint")
    if payload["baseline_fingerprint_after"] != initial_fingerprint and not resume:
        raise ResearchRunError("the frozen baseline copy changed during training")
    if not all(payload["integrity_after"][key] for key in ("dialogue_d1_unchanged", "adapter_unchanged", "yaml_unchanged", "checkpoint_unchanged", "configuration_unchanged")):
        raise ResearchRunError("frozen assets changed during the run")
    if gate_after["decision"] != "DENY":
        raise ResearchRunError("the real-data gate changed during the run")
    return payload


def _validate_mapping(payload: dict) -> dict:
    encoded = json.dumps(payload)
    parsed = json.loads(encoded)
    # load_experiment_config reads a file. Validate through the same rules.
    missing = [key for key in (
        "experiment_id",
        "dataset_source",
        "model",
        "context_frames",
        "seed",
        "initialization_seed",
        "device",
        "threads",
        "steps",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "grad_clip",
        "checkpoint_interval",
    ) if key not in parsed]
    if missing:
        raise ResearchRunError(f"experiment config is missing {missing}")
    shadow = dict(parsed)
    # Call the file loader rules without writing the caller's file.
    if shadow["dataset_source"] != "canonical":
        raise ResearchRunError("MD-036 loads only the canonical synthetic dataset")
    if shadow["model"] != "candidate_c":
        raise ResearchRunError("MD-036 trains only an experimental Candidate C copy")
    if shadow["device"] != "cpu":
        raise ResearchRunError("MD-036 trains on CPU only")
    if int(shadow["context_frames"]) != CONTEXT_FRAMES:
        raise ResearchRunError("context length must stay 150")
    if int(shadow["seed"]) != SEED or int(shadow["initialization_seed"]) != INIT_SEED:
        raise ResearchRunError("seeds must match the MD-028 synthetic run")
    if int(shadow["batch_size"]) != 1:
        raise ResearchRunError("the existing loss path trains one example at a time")
    if float(shadow["learning_rate"]) != float(HYPERPARAMETERS["learning_rate"]):
        raise ResearchRunError("learning rate must match the existing synthetic optimizer")
    if float(shadow["weight_decay"]) != float(HYPERPARAMETERS["weight_decay"]):
        raise ResearchRunError("weight decay must match the existing synthetic optimizer")
    if float(shadow["grad_clip"]) != float(HYPERPARAMETERS["grad_clip"]):
        raise ResearchRunError("gradient clip must match the existing synthetic step")
    if int(shadow["steps"]) < 1:
        raise ResearchRunError("steps must be positive")
    if int(shadow["threads"]) < 1:
        raise ResearchRunError("thread count must be positive")
    if int(shadow["checkpoint_interval"]) < 1:
        raise ResearchRunError("checkpoint interval must be positive")
    return shadow


def _checkpoint_metadata(config, dataset, initial_fingerprint, initial_state, steps: int, aborted) -> dict:
    return {
        "dataset_sha256": dataset["sha256"],
        "dataset_fingerprint": dataset["fingerprint"],
        "initial_fingerprint": initial_fingerprint,
        "initial_state": initial_state,
        "optimizer_steps": steps,
        "aborted": aborted,
        "seed": int(config["seed"]),
        "initialization_seed": int(config["initialization_seed"]),
        "context_frames": int(config["context_frames"]),
        "learning_rate": float(config["learning_rate"]),
    }
