"""MD-010 readiness report. No optimizer step, no download, no weight update."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.checkpoint_io import load_readiness, save_readiness  # noqa: E402
from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, DialogueD1  # noqa: E402
from microduplex.joint_loss import (  # noqa: E402
    CODEBOOK_WEIGHTS,
    TERM_WEIGHTS,
    assert_same_codec_ids,
    encodec_frames_per_teacher_frame,
    joint_loss,
)
from microduplex.train_forward import sequence_forward  # noqa: E402
from microduplex.train_manifest import accept_training_rows, inventory  # noqa: E402

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
EXPECTED_CHECKPOINT = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"
EXPECTED_ADAPTER = "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953"
EXPECTED_DIALOGUE = "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa"
PACKAGE_LIMIT = 200_000_000
FROZEN = (
    "microduplex/dialogue_d1.py",
    "microduplex/encodec_stream.py",
    "microduplex/md007_kernels.py",
    "docs/MD005_TRAINING_PLAN.md",
    "docs/MD006_DATA_READINESS.md",
    "docs/MD003A5_PROJECT_HOLD.md",
)
CELLS = (("cpu", 150), ("cpu", 600), ("cpu", 1200), ("mps", 150), ("mps", 600), ("mps", 1200))


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _loss_validation() -> dict:
    torch.manual_seed(4)
    model = DialogueD1()
    model.reset_deterministic()
    model.eval()
    user = torch.randint(0, 1024, (1, 3, 8))
    companion = torch.randint(0, 1024, (1, 3, 8))
    language = torch.tensor([[0, 1, 2]])
    with torch.no_grad():
        sequence = sequence_forward(model, user, companion, language, companion)["hidden"]
        stepped = []
        for index in range(3):
            hidden, _heads = model.temporal_step(user[:, index], companion[:, index], language[:, index])
            stepped.append(hidden)
    max_abs = float((sequence - torch.stack(stepped, dim=1)).abs().max())
    model.train()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    short_user = torch.randint(0, 1024, (1, 2, 8))
    short_language = torch.zeros(1, 2, dtype=torch.long)
    outputs = sequence_forward(model, short_user, short_user, short_language, short_user)
    result = joint_loss(
        outputs["code_logits"],
        short_user,
        torch.ones(1, 2, 8, dtype=torch.bool),
        outputs["user_activity"],
        torch.zeros(1, 2, dtype=torch.long),
        torch.ones(1, 2, dtype=torch.bool),
        outputs["companion_activity"],
        torch.ones(1, 2, dtype=torch.long),
        torch.ones(1, 2, dtype=torch.bool),
        outputs["turn_mode"],
        torch.zeros(1, 2, dtype=torch.long),
        torch.ones(1, 2, dtype=torch.bool),
    )
    result["loss"].backward()
    changed = sum(int(not torch.equal(parameter, snapshot)) for parameter, snapshot in zip(model.parameters(), before))
    raised = False
    try:
        assert_same_codec_ids("mimi", "encodec")
    except ValueError:
        raised = True
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "readiness.pt"
        meta = save_readiness(path, model)
        other = DialogueD1()
        loaded = load_readiness(path, other)
        roundtrip = loaded["state_sha256"] == meta["state_sha256"] and meta["trained"] is False
    return {
        "source": "synthetic",
        "sequence_hidden_max_abs": max_abs,
        "sequence_matches_cached_step": max_abs <= 1e-5,
        "backward_parameters_changed": changed,
        "optimizer_step": False,
        "mimi_ids_rejected": raised,
        "teacher_frames_per_encodec_span": encodec_frames_per_teacher_frame(),
        "distill_default_weight": TERM_WEIGHTS["distill"],
        "codebook_weights_unnormalized": list(CODEBOOK_WEIGHTS),
        "term_weights": TERM_WEIGHTS,
        "checkpoint_roundtrip": roundtrip,
        "checkpoint_left_in_repo": False,
        "parameter_count": EXPECTED_PARAMETERS,
    }


def _hardware() -> list[dict]:
    rows = []
    script = ROOT / "microduplex" / "hardware_probe.py"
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
                    "error": (completed.stderr or completed.stdout)[-500:],
                    "optimizer_step": False,
                }
            )
    return rows


def _verdict(data: dict, loss: dict, hardware: list[dict], assets: dict) -> tuple[str, str]:
    implementation_ok = (
        assets["hashes_ok"]
        and assets["parameter_count"] == EXPECTED_PARAMETERS
        and loss["sequence_matches_cached_step"]
        and loss["backward_parameters_changed"] == 0
        and loss["checkpoint_roundtrip"]
        and loss["mimi_ids_rejected"]
    )
    if not implementation_ok:
        return "IMPLEMENTATION_BLOCKED", "A readiness check on the frozen d1 forward, the loss, or the checkpoint round-trip failed."
    blocked = [name for name, status in data["matrix"].items() if status == "BLOCKED"]
    measured = [row for row in hardware if row.get("status") == "measured" and row.get("parameters_changed") == 0]
    if blocked:
        return (
            "TRAINING_BLOCKED",
            "The loss, manifest checks, and checkpoint format run, and a backward pass leaves the weights unchanged. "
            f"Training stays closed because these gates are BLOCKED: {', '.join(blocked)}. "
            f"Forward and backward were measured on {len(measured)} of {len(hardware)} device/length cells. "
            "This verdict does not authorize a training run.",
        )
    if any(status != "READY" for status in data["matrix"].values()):
        return "PARTIALLY_READY", "Every hard block is clear and at least one gate is still partial."
    return "READY_FOR_TRAINING_REVIEW", "The listed gates are present. This verdict does not authorize a training run."


def _write_docs(report: dict) -> None:
    data = report["data"]
    loss = report["loss"]
    assets = report["assets"]
    lines = [
        "# MD-010 joint training readiness",
        "",
        f"Verdict: `{report['verdict']}`.",
        "",
        report["verdict_reason"],
        "",
        "No optimizer step ran. No weight was updated. No teacher and no dataset were downloaded. "
        "The frozen EnCodec checkpoint, the adapter, and `dialogue_d1.py` were not edited.",
        "",
        "## Gates",
        "",
        "| Gate | State |",
        "| --- | --- |",
        f"| Frozen d1 parameters | {assets['parameter_count']} |",
        f"| Frozen hashes | {assets['hashes_ok']} |",
        f"| Neural package bytes | {assets['encodec_bytes']} of {PACKAGE_LIMIT} |",
        f"| Sequence forward matches the cached step | {loss['sequence_matches_cached_step']} (max abs {loss['sequence_hidden_max_abs']:.3e}) |",
        f"| Backward leaves weights unchanged | {loss['backward_parameters_changed'] == 0} |",
        f"| Checkpoint round-trip, trained flag false | {loss['checkpoint_roundtrip']} |",
        f"| Mimi ids refused as EnCodec targets | {loss['mimi_ids_rejected']} |",
    ]
    for name, status in data["matrix"].items():
        lines.append(f"| {name} | {status} |")
    lines.extend(
        [
            "",
            "Language ids are Hindi 0, English 1, Hinglish 2, unspecified 3. "
            "Turn ids are silence 0, backchannel 1, hold 2, take-floor 3. "
            "A training sequence is `[batch, time, 8]` EnCodec ids. "
            "The companion tensor at time t is the previous companion frame. "
            "Depth is teacher-forced on the true previous codebook. "
            "The temporal mask is the training form of the KV cache.",
            "",
            f"Generated {report['generated_at']}.",
            "",
        ]
    )
    (ROOT / "docs" / "MD010_JOINT_TRAINING_READINESS.md").write_text("\n".join(lines))

    data_lines = [
        "# MD-010 data requirements",
        "",
        "Inventory only. Nothing was downloaded and nobody was recruited.",
        "",
        "| Gate | Status |",
        "| --- | --- |",
    ]
    for name, status in data["matrix"].items():
        data_lines.append(f"| {name} | {status} |")
    data_lines.extend(
        [
            "",
            f"Local FLEURS train manifest rows: {data['fleurs_train']['rows']}. "
            f"Eval manifest rows: {data['fleurs_eval']['rows']}. "
            f"Processed wav files: {data['processed_wavs']}. "
            f"Hinglish rows in those manifests: {data['fleurs_train']['hinglish_rows'] + data['fleurs_eval']['hinglish_rows']}.",
            "",
            "Usable read-speech durations already on disk, seconds:",
            "",
        ]
    )
    for key, seconds in {**data["fleurs_train"].get("duration_seconds", {}), **data["fleurs_eval"].get("duration_seconds", {})}.items():
        data_lines.append(f"- {key}: {seconds}")
    data_lines.extend(
        [
            "",
            f"Consent version `{data['consent_version']}` is approved: {data['consent_approved']}. "
            f"Recorded usable minutes in the MD-003A3 readiness file: {json.dumps(data['usable_minutes_record'])}. "
            f"Usable recordings: {data['usable_recordings']}. Recruitment started: {data['recruitment_started']}.",
            "",
            "FLEURS is one-speaker read speech. A row there does not supply a second channel, an overlap span, "
            "an interruption, a backchannel, or Hinglish. The joint manifest accepts a row only when both speakers, "
            "an approved active consent id, 24 kHz, two channels, and all seven label flags are present. "
            "A speaker or recording id that appears in train and in validation or test is rejected. "
            "A synthetic row is rejected unless a harness explicitly allows it, and that allowance is not a training set.",
            "",
            data["note"],
            "",
        ]
    )
    (ROOT / "docs" / "MD010_DATA_REQUIREMENTS.md").write_text("\n".join(data_lines) + "\n")

    teacher = f"""# MD-010 teacher supervision

Moshi is the candidate English duplex teacher. No Moshi file, no Mimi file, and no Human-1 file was downloaded.

Hard acoustic targets are the ids from the frozen EnCodec 24 kHz 6 kbps encoder. A later run that is allowed to load a teacher would decode or use the teacher waveform, resample to 24 kHz, and encode that waveform with this frozen checkpoint. Those EnCodec ids are the cross-entropy targets.

Mimi ids and EnCodec ids are different symbols. `assert_same_codec_ids` rejects a Mimi-to-EnCodec id loss. One Moshi frame is 80 ms. One EnCodec frame is 13.333 ms. That span is {loss['teacher_frames_per_encodec_span']} EnCodec frames. The alignment is time. It is not an id lookup.

Optional distillation is a masked mean-squared error between hidden tensors that already share d1's 512-wide shape. d1 has no extra projection. The default distillation weight is {loss['distill_default_weight']}, so a missing teacher tensor adds nothing. Hinglish has no teacher in this design. Distillation does not replace overlap, interruption, or backchannel labels.
"""
    (ROOT / "docs" / "MD010_TEACHER_SUPERVISION.md").write_text(teacher)

    loss_doc = f"""# MD-010 loss specification

Eight codebook cross-entropies, a user-activity binary cross-entropy, a companion-activity binary cross-entropy, a 4-way turn cross-entropy, and an optional hidden distillation term.

Activity uses the 2-logit head as one score, `logit_active - logit_silent`, with binary cross-entropy on targets that are 0 or 1. Turn uses cross-entropy on classes 0..3. Each term has a mask. A frame with a false mask is unlabeled. The mean is taken over the true positions. An all-false mask contributes 0 and is reported as unlabeled. A positive weight with a missing target raises. The function does not invent a zero label.

Codebook weights, coarse to fine, before normalization: {list(CODEBOOK_WEIGHTS)}. An unlabeled book stays at zero and does not receive the weight of a labeled book.

Term weights: {json.dumps(TERM_WEIGHTS)}. `L_total` is the sum of the weighted labeled terms.

The synthetic check matched the cached temporal step within max abs {loss['sequence_hidden_max_abs']:.3e}. A backward pass changed {loss['backward_parameters_changed']} parameters. The targets in that check were synthetic ids, marked as such, and are not a corpus.
"""
    (ROOT / "docs" / "MD010_LOSS_SPECIFICATION.md").write_text(loss_doc)

    hw_lines = [
        "# MD-010 local hardware feasibility",
        "",
        f"Machine {report['machine']}, Python {report['python']}, PyTorch {report['torch']}. "
        "Each cell is a fresh process, one forward and one backward, synthetic ids, no optimizer step.",
        "",
        "| Device | Length | Status | Forward s | Backward s | Parameters changed | RSS bytes | MPS allocated |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["hardware"]:
        hw_lines.append(
            f"| {row.get('device')} | {row.get('length')} | {row.get('status')} | "
            f"{_num(row.get('forward_seconds'))} | {_num(row.get('backward_seconds'))} | "
            f"{row.get('parameters_changed', '—')} | {row.get('rss_bytes', '—')} | {_num(row.get('mps_allocated_bytes')) if isinstance(row.get('mps_allocated_bytes'), int) else '—'} |"
        )
    hw_lines.extend(
        [
            "",
            "Lengths 150, 600, and 1200 are the temporal sequence, which is also the KV context at the last frame. "
            "RSS is the process footprint. The MPS column is device memory after the backward. "
            "The first MPS cell includes shader setup. "
            "Android and iOS were not measured. A successful backward on this laptop is a memory measurement, not a training approval.",
            "",
        ]
    )
    (ROOT / "docs" / "MD010_LOCAL_HARDWARE_FEASIBILITY.md").write_text("\n".join(hw_lines))


def _num(value) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return "—"


def main() -> None:
    before = {name: _sha(ROOT / name) for name in FROZEN}
    data = inventory(ROOT)
    leaked = accept_training_rows(
        [
            {"source": "recording", "split": "train", "language": "hindi", "sample_rate": 24000, "channels": 2,
             "user_speaker": "a", "companion_speaker": "b", "recording_id": "r1", "consent_status": "approved",
             "withdrawal_status": "active", "consent_id": "c1",
             "labels": {name: True for name in ("codes", "user_activity", "companion_activity", "turn", "overlap", "interruption", "backchannel")}},
            {"source": "recording", "split": "test", "language": "english", "sample_rate": 24000, "channels": 2,
             "user_speaker": "a", "companion_speaker": "d", "recording_id": "r2", "consent_status": "approved",
             "withdrawal_status": "active", "consent_id": "c2",
             "labels": {name: True for name in ("codes", "user_activity", "companion_activity", "turn", "overlap", "interruption", "backchannel")}},
        ]
    )
    data["leak_probe_rejected_shared_speaker"] = leaked["accepted"] == 0 and bool(leaked["leaks"])
    print("loss validation", flush=True)
    loss = _loss_validation()
    hardware = _hardware()
    after = {name: _sha(ROOT / name) for name in FROZEN}
    encodec_bytes = CHECKPOINT.stat().st_size
    assets = {
        "parameter_count": sum(parameter.numel() for parameter in DialogueD1().parameters()),
        "dialogue_sha256": before["microduplex/dialogue_d1.py"],
        "adapter_sha256": before["microduplex/encodec_stream.py"],
        "checkpoint_sha256": _sha(CHECKPOINT),
        "hashes_ok": before["microduplex/dialogue_d1.py"] == EXPECTED_DIALOGUE
        and before["microduplex/encodec_stream.py"] == EXPECTED_ADAPTER
        and _sha(CHECKPOINT) == EXPECTED_CHECKPOINT,
        "historical_unchanged": before == after,
        "encodec_bytes": encodec_bytes,
        "package_limit_bytes": PACKAGE_LIMIT,
        "package_within_limit": encodec_bytes < PACKAGE_LIMIT,
        "dialogue_checkpoint_written": False,
        "trained": False,
    }
    report = {
        "milestone": "MD-010",
        "data": data,
        "loss": loss,
        "hardware": hardware,
        "assets": assets,
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    verdict, reason = _verdict(data, loss, hardware, assets)
    report["verdict"] = verdict
    report["verdict_reason"] = reason
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "md010_data_readiness.json").write_text(json.dumps({"verdict": verdict, **data}, indent=2) + "\n")
    (ROOT / "reports" / "md010_loss_validation.json").write_text(json.dumps({"verdict": verdict, **loss}, indent=2) + "\n")
    (ROOT / "reports" / "md010_hardware_feasibility.json").write_text(json.dumps({"verdict": verdict, "cells": hardware}, indent=2) + "\n")
    (ROOT / "reports" / "md010_asset_integrity.json").write_text(json.dumps({"verdict": verdict, **assets}, indent=2) + "\n")
    _write_docs(report)
    print(verdict, flush=True)


if __name__ == "__main__":
    main()
