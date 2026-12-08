"""Aggregate MD-011 measurements. Frozen files are only hashed, never written."""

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
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import EXPECTED_PARAMETERS  # noqa: E402
from microduplex.live_pipeline import MacSpeechPipeline, load_frozen_codec  # noqa: E402
from microduplex.md011_experimental import (  # noqa: E402
    CANDIDATES,
    ENCODEC_BYTES,
    PACKAGE_LIMIT,
    ExperimentalDialogue,
    kv_bytes,
    macs,
    package_bytes,
    weight_bytes,
)
from microduplex.md011_tail import investigate  # noqa: E402

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
EXPECTED_CHECKPOINT = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"
EXPECTED_ADAPTER = "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953"
EXPECTED_DIALOGUE = "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa"
FROZEN = (
    "microduplex/dialogue_d1.py",
    "microduplex/encodec_stream.py",
    "microduplex/md007_kernels.py",
    "docs/MD008B_NATIVE_ARM64.md",
    "docs/MD009_MPS_FEASIBILITY.md",
    "docs/MD010_JOINT_TRAINING_READINESS.md",
)
CELLS = [
    ("d1", "cpu", 150, "fp32"),
    ("d1", "cpu", 600, "fp32"),
    ("d1", "cpu", 1200, "fp32"),
    ("b", "cpu", 150, "fp32"),
    ("b", "cpu", 600, "fp32"),
    ("b", "cpu", 1200, "fp32"),
    ("c", "cpu", 150, "fp32"),
    ("c", "cpu", 600, "fp32"),
    ("c", "cpu", 1200, "fp32"),
    ("d1", "cpu", 600, "fp16"),
    ("d1", "cpu", 1200, "fp16"),
    ("d1", "cpu", 600, "int8"),
    ("d1", "cpu", 1200, "int8"),
    ("d1", "mps", 600, "fp32"),
    ("d1", "mps", 1200, "fp32"),
    ("c", "mps", 600, "fp32"),
    ("c", "mps", 1200, "fp32"),
]
DEADLINE_MS = 1000.0 / 75.0


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cell(shape: str, device: str, context: int, precision: str) -> dict:
    print(f"cell {shape} {device} ctx {context} {precision}", flush=True)
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "md011_bench_cell.py"),
            "--shape",
            shape,
            "--device",
            device,
            "--context",
            str(context),
            "--precision",
            precision,
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    if completed.returncode == 0 and completed.stdout.strip():
        return json.loads(completed.stdout.strip().splitlines()[-1])
    return {
        "status": "failed",
        "shape": shape,
        "device": device,
        "context": context,
        "precision": precision,
        "returncode": completed.returncode,
        "error": (completed.stderr or completed.stdout)[-800:],
        "optimizer_step": False,
    }


def _architectures() -> list[dict]:
    rows = []
    for shape in CANDIDATES:
        model = ExperimentalDialogue(shape)
        model.reset_deterministic()
        dialogue = weight_bytes(model)
        fp32 = package_bytes(dialogue)
        fp16 = package_bytes(dialogue // 2)
        rows.append(
            {
                "name": shape.name,
                "temporal_layers": shape.temporal_layers,
                "temporal_width": shape.temporal_width,
                "temporal_heads": shape.temporal_heads,
                "temporal_kv": shape.temporal_kv,
                "temporal_ff": shape.temporal_ff,
                "depth_layers": shape.depth_layers,
                "depth_width": shape.depth_width,
                "depth_heads": shape.depth_heads,
                "depth_kv": shape.depth_kv,
                "depth_ff": shape.depth_ff,
                "codebooks": 8,
                "parallel_codebooks": False,
                "parameters": model.parameter_count(),
                "fp32_weight_bytes": dialogue,
                "fp32_package": fp32,
                "fp16_package_arithmetic": fp16,
                "int8_package": "measured only if a quantized file is written",
                "macs": {str(context): macs(shape, context) for context in (150, 600, 1200)},
                "kv_bytes_fp32": {str(context): kv_bytes(shape, context) for context in (150, 600, 1200)},
                "head_dim": shape.temporal_width // shape.temporal_heads,
            }
        )
    return rows


def _int8_file() -> dict:
    try:
        torch.backends.quantized.engine = "qnnpack"
        model = ExperimentalDialogue(CANDIDATES[0])
        model.eval()
        quantized = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "md011_d1_dynamic_int8.pt"
            torch.save(quantized.state_dict(), path)
            payload = path.read_bytes()
        return {
            "status": "written_then_deleted",
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "retained": False,
            "package": package_bytes(len(payload)),
        }
    except Exception as exc:
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}", "retained": False}


def _runtime() -> dict:
    found = {}
    for name in ("onnxruntime", "coremltools"):
        try:
            __import__(name)
            found[name] = "importable"
        except Exception as exc:
            found[name] = f"unavailable: {type(exc).__name__}"
    try:
        traced = torch.jit.trace(nn.Linear(8, 4), torch.zeros(1, 8))
        found["torchscript_linear"] = traced is not None
    except Exception as exc:
        found["torchscript_linear"] = f"{type(exc).__name__}: {exc}"
    found["stateful_d1_export"] = "not produced; the KV cache and the eight depth steps stay in the PyTorch loop"
    return found


def _verdict(cells: list[dict]) -> tuple[str, str]:
    measured = [row for row in cells if row.get("status") == "measured" and row.get("codebooks") == 8]
    passing = [
        row
        for row in measured
        if row.get("device") == "cpu"
        and row.get("context") in (600, 1200)
        and row.get("complete_ms", {}).get("p50", 1e9) <= DEADLINE_MS
    ]
    by_key = {}
    for row in passing:
        by_key.setdefault((row["shape"], row["precision"]), set()).add(row["context"])
    winners = [key for key, contexts in by_key.items() if contexts >= {600, 1200}]
    if winners:
        name = ", ".join(f"{shape}/{precision}" for shape, precision in winners)
        return (
            "REALTIME_ARCHITECTURE_CANDIDATE_FOUND",
            f"{name} complete-frame p50 is at or under {DEADLINE_MS:.3f} ms at context 600 and context 1200 "
            "on this Mac, codec included, eight codebooks. The p99 of those cells is still over 13.333 ms, "
            "so this is not a no-underrun result. RTF 0.70 was not met. Android and iOS were not measured. "
            "The frozen d1 model was not replaced.",
        )
    if measured:
        return (
            "ARCHITECTURE_IMPROVEMENT_INSUFFICIENT",
            "Candidates were measured with the codec in the frame clock. "
            "None kept complete-frame p50 at or under 13.333 ms at both context 600 and context 1200.",
        )
    return "IMPLEMENTATION_BLOCKED", "No candidate completed a measured eight-codebook frame."


def main() -> None:
    before = {name: _sha(ROOT / name) for name in FROZEN}
    before_checkpoint = _sha(CHECKPOINT)
    cells = [_cell(*item) for item in CELLS]
    print("tail", flush=True)
    tail = investigate()
    print("duplex", flush=True)
    duplex = MacSpeechPipeline(codec=load_frozen_codec()).exercise_duplex()
    architectures = _architectures()
    int8 = _int8_file()
    runtime = _runtime()
    after = {name: _sha(ROOT / name) for name in FROZEN}
    assets = {
        "dialogue_sha256": before["microduplex/dialogue_d1.py"],
        "adapter_sha256": before["microduplex/encodec_stream.py"],
        "checkpoint_sha256": before_checkpoint,
        "checkpoint_bytes": CHECKPOINT.stat().st_size,
        "hashes_ok": before["microduplex/dialogue_d1.py"] == EXPECTED_DIALOGUE
        and before["microduplex/encodec_stream.py"] == EXPECTED_ADAPTER
        and before_checkpoint == EXPECTED_CHECKPOINT
        and CHECKPOINT.stat().st_size == ENCODEC_BYTES,
        "historical_unchanged": before == after and _sha(CHECKPOINT) == before_checkpoint,
        "parameter_count_d1": EXPECTED_PARAMETERS,
        "trained": False,
        "optimizer_step": False,
    }
    verdict, reason = _verdict(cells)
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    baseline = [row for row in cells if row.get("shape") == "d1" and row.get("precision") == "fp32" and row.get("device") == "cpu"]
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "md011_baseline_benchmark.json").write_text(
        json.dumps({"generated_at": stamp, "machine": platform.machine(), "torch": torch.__version__, "cells": baseline}, indent=2) + "\n"
    )
    (ROOT / "reports" / "md011_candidate_benchmarks.json").write_text(
        json.dumps({"generated_at": stamp, "deadline_ms": DEADLINE_MS, "cells": cells, "runtime": runtime}, indent=2) + "\n"
    )
    (ROOT / "reports" / "md011_architecture_comparison.json").write_text(
        json.dumps({"generated_at": stamp, "shapes": architectures, "int8_artifact": int8}, indent=2) + "\n"
    )
    (ROOT / "reports" / "md011_asset_integrity.json").write_text(json.dumps({"generated_at": stamp, **assets}, indent=2) + "\n")
    (ROOT / "reports" / "md011_final_verdict.json").write_text(
        json.dumps(
            {
                "verdict": verdict,
                "reason": reason,
                "generated_at": stamp,
                "mac_is_not_mobile": True,
                "android_ios_measured": False,
                "frozen_d1_replaced": False,
                "tail": tail,
                "duplex_structural": duplex,
                "assets": assets,
            },
            indent=2,
        )
        + "\n"
    )
    print(verdict, flush=True)


if __name__ == "__main__":
    main()
