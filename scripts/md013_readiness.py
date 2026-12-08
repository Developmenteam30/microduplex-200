"""MD-013 Candidate C readiness. No optimizer step, no download, no weight update."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.candidate_c_checkpoint import (  # noqa: E402
    load_random_baseline,
    provenance_allows,
    save_random_baseline,
)
from microduplex.candidate_c_config import load_config, matches_implementation, render_yaml  # noqa: E402
from microduplex.candidate_c_loss_check import run_checks  # noqa: E402
from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, DialogueD1  # noqa: E402
from microduplex.md011_experimental import CANDIDATE_C, ENCODEC_BYTES, ExperimentalDialogue, package_bytes, weight_bytes  # noqa: E402
from microduplex.train_manifest import inventory  # noqa: E402

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
EXPECTED_CHECKPOINT = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"
EXPECTED_ADAPTER = "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953"
EXPECTED_DIALOGUE = "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa"
CONFIG_PATH = ROOT / "configs" / "candidate_c_training.yaml"
CELLS = (("cpu", 150), ("cpu", 600), ("cpu", 1200), ("mps", 150), ("mps", 600), ("mps", 1200))
CONVERSATIONAL_FIELDS = (
    "conversation_id",
    "sample_rate",
    "user_audio_path",
    "companion_audio_path",
    "language",
    "speaker_ids",
    "segments",
    "consent_id",
    "consent_version",
    "licence_reference",
    "split",
    "provenance_reference",
)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assets() -> dict:
    dialogue = _sha(ROOT / "microduplex" / "dialogue_d1.py")
    adapter = _sha(ROOT / "microduplex" / "encodec_stream.py")
    checkpoint = _sha(CHECKPOINT)
    return {
        "dialogue_sha256": dialogue,
        "adapter_sha256": adapter,
        "encodec_sha256": checkpoint,
        "encodec_bytes": CHECKPOINT.stat().st_size,
        "hashes_ok": (
            dialogue == EXPECTED_DIALOGUE
            and adapter == EXPECTED_ADAPTER
            and checkpoint == EXPECTED_CHECKPOINT
            and CHECKPOINT.stat().st_size == ENCODEC_BYTES
        ),
        "d1_parameters": sum(parameter.numel() for parameter in DialogueD1().parameters()),
    }


def _hours(blob: dict) -> dict:
    seconds = sum(float(value) for value in blob.get("duration_seconds", {}).values())
    return {"usable_seconds": seconds, "usable_hours": seconds / 3600.0}


def _data() -> dict:
    data = inventory(ROOT)
    sample_path = ROOT / "datasets" / "external" / "fleurs" / "manifest.jsonl"
    sample = json.loads(sample_path.read_text(encoding="utf-8").splitlines()[0])
    train_hours = _hours(data["fleurs_train"])
    eval_hours = _hours(data["fleurs_eval"])
    data["usable_read_speech_seconds"] = train_hours["usable_seconds"] + eval_hours["usable_seconds"]
    data["usable_read_speech_hours"] = data["usable_read_speech_seconds"] / 3600.0
    data["fleurs_sample_fields"] = {
        "speaker_pseudonym": sample.get("speaker_pseudonym"),
        "original_sample_rate": sample.get("original_sample_rate"),
        "processed_sample_rate": sample.get("processed_sample_rate"),
        "channels_field_present": "channels" in sample,
        "user_audio_path_present": "user_audio_path" in sample,
        "companion_audio_path_present": "companion_audio_path" in sample,
    }
    data["conversational_manifest_fields"] = list(CONVERSATIONAL_FIELDS)
    data["conversational_rows"] = 0
    data["missing_categories"] = [
        "hindi_conversational_two_channel",
        "english_conversational_two_channel",
        "hinglish_conversational",
        "overlap_annotations",
        "interruption_annotations",
        "backchannel_annotations",
        "speaker_ids",
        "segment_timestamps",
        "separate_user_and_companion_channels",
        "approved_consent_or_licence_for_conversation",
    ]
    return data


def _checkpoint(assets: dict) -> dict:
    model = ExperimentalDialogue(CANDIDATE_C)
    model.reset_deterministic()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "machine": platform.machine(),
        "pytorch_threads": 4,
    }
    inventory_refs = {}
    for name in ("manifest.jsonl", "eval_manifest.jsonl"):
        path = ROOT / "datasets" / "external" / "fleurs" / name
        if path.is_file():
            inventory_refs[name] = _sha(path)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "candidate_c_random_baseline.pt"
        meta = save_random_baseline(
            path,
            model,
            assets={"encodec_sha256": assets["encodec_sha256"], "adapter_sha256": assets["adapter_sha256"], "inventory_references": inventory_refs},
            environment=environment,
        )
        other = ExperimentalDialogue(CANDIDATE_C)
        loaded = load_random_baseline(path, other)
        restored = all(torch.equal(left, right) for left, right in zip(other.parameters(), model.parameters()))
        source_unchanged = all(torch.equal(parameter, snapshot) for parameter, snapshot in zip(model.parameters(), before))
        file_bytes = meta["file_bytes"]
    refused = {
        "trained_without_provenance": not provenance_allows("candidate_c_trained", {"training_authorized": False, "optimizer_steps": 0}),
        "in_progress_without_run": not provenance_allows("candidate_c_training_in_progress", {"training_authorized": True, "optimizer_steps": 1}),
        "ready_while_gates_blocked": not provenance_allows(
            "candidate_c_training_ready",
            {"training_authorized": False, "optimizer_steps": 0, "data_gates_clear": False},
        ),
    }
    return {
        "roundtrip": loaded["state_sha256"] == meta["state_sha256"] and restored,
        "source_weights_unchanged": source_unchanged,
        "trained": False,
        "state": loaded["state"],
        "optimizer_steps": loaded["optimizer_steps"],
        "file_bytes": file_bytes,
        "left_in_repo": False,
        "refused": refused,
        "format": loaded["format"],
    }


def _hardware() -> list[dict]:
    rows = []
    script = ROOT / "microduplex" / "candidate_c_probe.py"
    for device, length in CELLS:
        print(f"hardware {device} {length}", flush=True)
        completed = subprocess.run(
            [sys.executable, str(script), "--device", device, "--length", str(length)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        if completed.returncode == 0 and completed.stdout.strip():
            rows.append(json.loads(completed.stdout.strip().splitlines()[-1]))
        else:
            rows.append(
                {
                    "device": device,
                    "length": length,
                    "status": "failed",
                    "returncode": completed.returncode,
                    "error": (completed.stderr or completed.stdout)[-800:],
                    "optimizer_step": False,
                }
            )
    return rows


def _verdict(assets: dict, loss: dict, data: dict, hardware: list[dict], checkpoint: dict, config_ok: bool) -> tuple[str, str]:
    implementation_ok = (
        assets["hashes_ok"]
        and assets["d1_parameters"] == EXPECTED_PARAMETERS
        and config_ok
        and loss["shapes_match"]
        and loss["teacher_force_book0_unchanged"]
        and loss["teacher_force_book1_changes"]
        and loss["backward_parameters_changed"] == 0
        and loss["empty_mask_supervised_terms"] == 0
        and loss["invalid_activity_rejected"]
        and loss["mimi_ids_rejected"]
        and loss["distill_width_mismatch_rejected"]
        and checkpoint["roundtrip"]
        and checkpoint["source_weights_unchanged"]
        and checkpoint["trained"] is False
        and all(checkpoint["refused"].values())
    )
    if not implementation_ok:
        return "IMPLEMENTATION_BLOCKED", "A Candidate C readiness check on the forward, the loss, the configuration, or the checkpoint failed."
    blocked = [name for name, status in data["matrix"].items() if status == "BLOCKED"]
    measured = [row for row in hardware if row.get("status") == "measured" and row.get("parameters_changed") == 0]
    if blocked:
        return (
            "TRAINING_BLOCKED",
            "Candidate C matches the MD-012 shape, the joint loss runs, a backward pass changes 0 weights, and the baseline checkpoint round-trips. "
            f"Training stays closed because these gates are BLOCKED: {', '.join(blocked)}. "
            f"A single synthetic backward was measured on {len(measured)} of {len(hardware)} device/length cells. "
            "This verdict does not authorize a training run.",
        )
    return "PARTIALLY_READY", "The hard blocks listed in the data matrix are clear and at least one gate is still partial."


def main() -> None:
    CONFIG_PATH.write_text(render_yaml(), encoding="utf-8")
    before = _assets()
    if not before["hashes_ok"] or before["d1_parameters"] != EXPECTED_PARAMETERS:
        raise SystemExit("frozen asset mismatch before the readiness checks")
    loaded = load_config(CONFIG_PATH)
    model = ExperimentalDialogue(CANDIDATE_C)
    count = model.parameter_count()
    config_ok = matches_implementation(loaded, count)
    package = package_bytes(weight_bytes(model))
    loss = run_checks()
    data = _data()
    checkpoint = _checkpoint(before)
    hardware = _hardware()
    after = _assets()
    verdict, reason = _verdict(before, loss, data, hardware, checkpoint, config_ok)
    report_dir = ROOT / "reports"
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    architecture = {
        "stamp_utc": stamp,
        "model_id": loaded["model_id"],
        "architecture_version": loaded["architecture_version"],
        "configuration_sha256": loaded["configuration_sha256"],
        "configuration_matches_implementation": config_ok,
        "parameter_count": count,
        "temporal": loaded["temporal"],
        "depth": loaded["depth"],
        "context_limit": loaded["context_limit"],
        "codebooks": loaded["codebooks"],
        "codebook_vocab": loaded["codebook_vocab"],
        "shapes": loss["shapes"],
        "package": package,
        "replaces_d1": False,
        "d1_parameters": before["d1_parameters"],
    }
    (report_dir / "md013_architecture_integrity.json").write_text(json.dumps(architecture, indent=2) + "\n", encoding="utf-8")
    (report_dir / "md013_data_readiness.json").write_text(json.dumps({"stamp_utc": stamp, **data}, indent=2) + "\n", encoding="utf-8")
    teacher = {
        "stamp_utc": stamp,
        "teacher_downloaded": False,
        "teacher_executed": False,
        "approved_teacher": None,
        "distill_weight": loss["distill_default_weight"],
        "student_hidden": 256,
        "student_codec": "encodec_24khz_6kbps",
        "mimi_ids_rejected": loss["mimi_ids_rejected"],
        "width_mismatch_rejected": loss["distill_width_mismatch_rejected"],
        "conversion": [
            "Teacher weights stay in their own store and were not fetched.",
            "Teacher execution stays in its own environment and was not started.",
            "A future waveform is resampled to 24000 Hz.",
            "The frozen student EnCodec checkpoint encodes that waveform to eight codebook ids.",
            "Those ids are the only hard acoustic targets.",
            "One 80 ms teacher frame spans six 13.333 ms EnCodec frames. The ratio is time, not token ids.",
            "A soft hidden target must already have shape [batch, time, 256]. Candidate C has no projection.",
            "Alignment metadata is stored apart from the student token file.",
        ],
        "local_m1_teacher_inference": "unmeasured",
        "final_companion_inference": "offline student EnCodec plus Candidate C",
    }
    (report_dir / "md013_teacher_readiness.json").write_text(json.dumps(teacher, indent=2) + "\n", encoding="utf-8")
    (report_dir / "md013_loss_validation.json").write_text(json.dumps({"stamp_utc": stamp, **loss}, indent=2) + "\n", encoding="utf-8")
    (report_dir / "md013_hardware_feasibility.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "machine": platform.platform(),
                "processor": platform.machine(),
                "torch": torch.__version__,
                "logical_cpus": 8,
                "pytorch_threads": 4,
                "ram_bytes_nominal": 8 * 1024 * 1024 * 1024,
                "cells": hardware,
                "full_training_run": False,
                "note": "Each cell is one synthetic batch of size 1. Adam moment bytes are an estimate. No optimizer step ran.",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (report_dir / "md013_checkpoint_validation.json").write_text(json.dumps({"stamp_utc": stamp, **checkpoint}, indent=2) + "\n", encoding="utf-8")
    (report_dir / "md013_asset_integrity.json").write_text(
        json.dumps({"stamp_utc": stamp, "before": before, "after": after, "unchanged": before == after}, indent=2) + "\n",
        encoding="utf-8",
    )
    (report_dir / "md013_final_verdict.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "verdict": verdict,
                "reason": reason,
                "training_authorized": False,
                "optimizer_step": False,
                "configuration_sha256": loaded["configuration_sha256"],
                "parameter_count": count,
                "package_bytes": package["total_bytes"],
                "package_remaining_bytes": package["remaining_bytes"],
                "replaces_d1": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(verdict)


if __name__ == "__main__":
    main()
