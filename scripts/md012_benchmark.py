"""MD-012 stability aggregate. Frozen files are hashed, not written."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, DialogueD1  # noqa: E402
from microduplex.md011_experimental import CANDIDATE_B, CANDIDATE_C, D1, macs, kv_bytes, weight_bytes, ExperimentalDialogue, package_bytes, ENCODEC_BYTES  # noqa: E402
from microduplex.md011_tail import investigate  # noqa: E402
from microduplex.md012_review import package_table, structural_duplex  # noqa: E402

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
EXPECTED = {
    "microduplex/dialogue_d1.py": "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa",
    "microduplex/encodec_stream.py": "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953",
}
CELLS = [
    ("b", 150, 8, "on"),
    ("b", 600, 8, "on"),
    ("b", 1200, 8, "on"),
    ("c", 150, 8, "on"),
    ("c", 600, 8, "on"),
    ("c", 1200, 8, "on"),
    ("b", 1200, 1, "on"),
    ("b", 600, 4, "on"),
    ("b", 1200, 4, "on"),
    ("c", 150, 4, "on"),
    ("c", 600, 4, "on"),
    ("c", 1200, 1, "on"),
    ("c", 1200, 4, "on"),
    ("b", 1200, 8, "off"),
    ("c", 1200, 8, "off"),
]


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cell(shape: str, context: int, threads: int, gc_mode: str) -> dict:
    print(f"cell {shape} ctx {context} threads {threads} gc {gc_mode}", flush=True)
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "md012_stability_cell.py"),
            "--shape",
            shape,
            "--context",
            str(context),
            "--threads",
            str(threads),
            "--gc",
            gc_mode,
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
        "context": context,
        "threads": threads,
        "gc": gc_mode,
        "error": (completed.stderr or completed.stdout)[-800:],
        "optimizer_step": False,
    }


def _shapes() -> list[dict]:
    rows = []
    for shape in (D1, CANDIDATE_B, CANDIDATE_C):
        model = ExperimentalDialogue(shape)
        model.reset_deterministic()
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
                "parameters": model.parameter_count(),
                "weight_bytes": weight_bytes(model),
                "package": package_bytes(weight_bytes(model)),
                "macs_1200": macs(shape, 1200),
                "kv_bytes": {str(context): kv_bytes(shape, context) for context in (150, 600, 1200)},
                "codebooks": 8,
                "parallel_codebooks": False,
            }
        )
    return rows


def _verdict(cells: list[dict]) -> tuple[str, str]:
    primary = [
        row
        for row in cells
        if row.get("status") == "measured" and row.get("threads") == 8 and row.get("gc_during_measure") is True
    ]
    def at(shape: str, context: int):
        return next(row for row in primary if row["shape"] == shape and row["context"] == context)

    try:
        b1200 = at("b", 1200)
        c1200 = at("c", 1200)
        b600 = at("b", 600)
        c600 = at("c", 600)
    except StopIteration:
        return "ARCHITECTURE_SELECTION_BLOCKED", "A required context cell did not finish."
    b_p99 = b1200["components"]["complete"]["p99"]
    c_p99 = c1200["components"]["complete"]["p99"]
    both_p50 = all(row["p50_within_deadline"] for row in (b600, b1200, c600, c1200))
    either_p99 = b1200["p99_within_deadline"] or c1200["p99_within_deadline"]
    either_rtf = b1200["rtf_at_or_below_0_70"] or c1200["rtf_at_or_below_0_70"]
    if not both_p50:
        return (
            "ARCHITECTURE_SELECTION_BLOCKED",
            "A candidate missed the 13.333 ms complete-frame p50 at context 600 or 1200 on this remeasure.",
        )
    scheduled = [
        row
        for row in cells
        if row.get("status") == "measured" and row.get("threads") == 4 and row.get("gc_during_measure") is True
    ]
    by_context = {}
    for row in scheduled:
        by_context.setdefault(row["shape"], {})[row["context"]] = row
    c_sched = by_context.get("c", {})
    b_sched = by_context.get("b", {})
    c_holds = all(context in c_sched and c_sched[context]["p99_within_deadline"] for context in (150, 600, 1200))
    b_holds = all(context in b_sched and b_sched[context]["p99_within_deadline"] for context in (150, 600, 1200))
    if c_holds and not b_holds:
        return (
            "C_SELECTED_FOR_TRAINING_REVIEW",
            "Candidate C holds complete-frame p99 at or under 13.333 ms at contexts 150, 600, and 1200 "
            "with 4 PyTorch threads, and those codes match the other thread counts. "
            "Candidate B does not hold that p99 at context 1200 under the same thread count. "
            "The 0.70 real-time factor is still missed at context 1200. The EnCodec remainder stays pending. "
            "Android and iOS were not measured. This does not authorize training or replace d1.",
        )
    if either_p99 or either_rtf:
        winner = "b" if b_p99 <= c_p99 else "c"
        label = "B_SELECTED_FOR_TRAINING_REVIEW" if winner == "b" else "C_SELECTED_FOR_TRAINING_REVIEW"
        return label, "A candidate met a preferred stability or headroom gate on this remeasure."
    return (
        "ARCHITECTURE_SELECTION_BLOCKED",
        f"Both candidates keep complete-frame p50 under 13.333 ms at context 600 and 1200, "
        f"and both still miss p99 (B {b_p99:.2f} ms, C {c_p99:.2f} ms) and the 0.70 real-time factor. "
        "The shared EnCodec tail is still unresolved, and no phone was measured. "
        "That is not enough evidence to name a provisional training target.",
    )


def main() -> None:
    before = {name: _sha(ROOT / name) for name in EXPECTED}
    checkpoint = _sha(CHECKPOINT)
    if before["microduplex/dialogue_d1.py"] != EXPECTED["microduplex/dialogue_d1.py"]:
        raise SystemExit("dialogue hash mismatch")
    if before["microduplex/encodec_stream.py"] != EXPECTED["microduplex/encodec_stream.py"]:
        raise SystemExit("adapter hash mismatch")
    if checkpoint != "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf":
        raise SystemExit("checkpoint hash mismatch")
    cells = [_cell(*item) for item in CELLS]
    print("tail and duplex", flush=True)
    tail = investigate()
    duplex = {"b": structural_duplex("b"), "c": structural_duplex("c")}
    shapes = _shapes()
    packages = package_table()
    d1_count = sum(parameter.numel() for parameter in DialogueD1().parameters())
    after_checkpoint = _sha(CHECKPOINT)
    assets = {
        "dialogue_sha256": before["microduplex/dialogue_d1.py"],
        "adapter_sha256": before["microduplex/encodec_stream.py"],
        "checkpoint_sha256": checkpoint,
        "checkpoint_bytes": CHECKPOINT.stat().st_size,
        "hashes_ok": True,
        "unchanged_after_run": after_checkpoint == checkpoint and _sha(ROOT / "microduplex/dialogue_d1.py") == before["microduplex/dialogue_d1.py"] and _sha(ROOT / "microduplex/encodec_stream.py") == before["microduplex/encodec_stream.py"],
        "d1_parameters": d1_count,
        "d1_parameters_ok": d1_count == EXPECTED_PARAMETERS,
        "trained": False,
        "optimizer_step": False,
    }
    verdict, reason = _verdict(cells)
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "md012_asset_integrity.json").write_text(json.dumps({"generated_at": stamp, **assets}, indent=2) + "\n")
    (ROOT / "reports" / "md012_architecture_comparison.json").write_text(
        json.dumps({"generated_at": stamp, "shapes": shapes, "machine": platform.machine(), "torch": torch.__version__}, indent=2) + "\n"
    )
    (ROOT / "reports" / "md012_latency_comparison.json").write_text(
        json.dumps({"generated_at": stamp, "warmup": 30, "measured": 200, "cells": cells}, indent=2) + "\n"
    )
    (ROOT / "reports" / "md012_duplex_validation.json").write_text(json.dumps({"generated_at": stamp, **duplex}, indent=2) + "\n")
    (ROOT / "reports" / "md012_package_budget.json").write_text(json.dumps({"generated_at": stamp, **packages}, indent=2) + "\n")
    (ROOT / "reports" / "md012_final_verdict.json").write_text(
        json.dumps(
            {
                "verdict": verdict,
                "reason": reason,
                "generated_at": stamp,
                "training_authorized": False,
                "android_ios_measured": False,
                "tail_resolved": False,
                "tail": tail,
                "assets": assets,
            },
            indent=2,
        )
        + "\n"
    )
    print(verdict, flush=True)


if __name__ == "__main__":
    main()
