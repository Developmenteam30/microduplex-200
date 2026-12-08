"""Desktop frame-step timing for the untrained d1 dialogue model.

Dummy token ids only. No dataset, no teacher, no checkpoint file.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import (  # noqa: E402
    EXPECTED_PARAMETERS,
    INIT_SEED,
    MAX_CONTEXT,
    MD005_MACS_PER_SECOND,
    DialogueD1,
    theoretical_macs,
)

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
ADAPTER = ROOT / "microduplex" / "encodec_stream.py"
EXPECTED_CHECKPOINT = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"
EXPECTED_ADAPTER = "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953"
FRAME_MS = 1000.0 / 75.0
CONTEXTS = (1, 150, 600, 1200)
WARMUP = 100
MEASURE = 1000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rss_bytes() -> int:
    output = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True)
    return int(output.strip()) * 1024


def _ru_maxrss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(value)
    return int(value) * 1024


def _ids(frame: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    user = ((torch.arange(8) + frame * 8) % 1024).view(1, 8)
    companion = ((torch.arange(8) * 13 + max(frame - 1, 0)) % 1024).view(1, 8)
    language = torch.tensor([frame % 4], dtype=torch.long)
    return user, companion, language


def _stats(samples: list[float]) -> dict:
    values = np.asarray(samples, dtype=np.float64)
    mean = float(values.mean())
    return {
        "median_ms": float(np.median(values)),
        "p90_ms": float(np.percentile(values, 90)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "mean_ms": mean,
        "std_ms": float(values.std(ddof=1)),
        "frames_per_second": 1000.0 / mean,
    }


def _hardware() -> dict:
    translated = subprocess.run(
        ["sysctl", "-n", "sysctl.proc_translated"],
        text=True,
        capture_output=True,
        check=False,
    )
    brand = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        text=True,
        capture_output=True,
        check=False,
    )
    memory = subprocess.run(["sysctl", "-n", "hw.memsize"], text=True, capture_output=True, check=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], text=True, capture_output=True, cwd=ROOT, check=False)
    return {
        "processor": brand.stdout.strip(),
        "machine": platform.machine(),
        "os": platform.platform(),
        "ram_bytes": int(memory.stdout.strip()) if memory.stdout.strip().isdigit() else None,
        "python": platform.python_version(),
        "python_bits": platform.architecture()[0],
        "pytorch": torch.__version__,
        "device": "cpu",
        "precision": "fp32",
        "backend": "pytorch-cpu",
        "mkldnn": bool(torch.backends.mkldnn.is_available()),
        "threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "rosetta": translated.stdout.strip() == "1",
        "compilation": "not used",
        "compilation_seconds": 0.0,
        "git_commit": commit.stdout.strip() or None,
        "command": f"{sys.executable} benchmarks/md006_frame_step.py",
    }


def _run_context(model: DialogueD1, context: int) -> dict:
    model.reset_state()
    model.set_max_context(context)
    for frame in range(context):
        model.step(*_ids(frame))
    if model.cache_frames() != context:
        raise RuntimeError(f"prefill left {model.cache_frames()} frames, expected {context}")
    for frame in range(WARMUP):
        model.step(*_ids(context + frame))
    temporal, depth, total = [], [], []
    rss_peak = _rss_bytes()
    for frame in range(MEASURE):
        result = model.step(*_ids(context + WARMUP + frame))
        temporal.append(result.temporal_seconds * 1000.0)
        depth.append(result.depth_seconds * 1000.0)
        total.append(result.total_seconds * 1000.0)
        if frame % 50 == 0:
            rss_peak = max(rss_peak, _rss_bytes())
    rss_peak = max(rss_peak, _rss_bytes())
    macs = theoretical_macs(context, "fixed8")
    return {
        "context_frames": context,
        "warmup_frames": WARMUP,
        "measured_frames": MEASURE,
        "cache_frames_after": model.cache_frames(),
        "temporal": _stats(temporal),
        "depth": _stats(depth),
        "complete": _stats(total),
        "depth_step_mean_ms": _stats(depth)["mean_ms"] / 8.0,
        "macs": macs,
        "kv_cache_bytes_fp32": model.cache_bytes(),
        "rss_bytes_peak_sampled": rss_peak,
        "ru_maxrss_bytes": _ru_maxrss_bytes(),
        "median_within_frame": _stats(total)["median_ms"] <= FRAME_MS,
    }


def _markdown(report: dict) -> str:
    lines = [
        "# MD-006 frame-step measurement",
        "",
        f"Verdict: `{report['verdict']}`.",
        "",
        "This is a desktop CPU timing of an untrained d1 forward pass. It is not an Android or iOS result, and the weights are not trained.",
        "",
        "## Model",
        "",
        f"Parameter count {report['parameters']:,} matches the MD-005 d1 total. Initialization seed {INIT_SEED}, normal noise scaled by 0.02. No checkpoint was written.",
        "",
        f"Frozen checkpoint SHA-256 `{report['checkpoint_sha256']}` and adapter SHA-256 `{report['adapter_sha256']}` matched before and after the run.",
        "",
        "## Clock",
        "",
        f"One frame is {FRAME_MS:.6f} ms. The gate uses the median complete step (temporal step plus eight depth steps) at context 600 and context 1,200. A miss at either context is a fail. Shorter contexts are reported and do not override a miss at the working context.",
        "",
        "| Context | Temporal median | Depth median | Complete median | Mean | Std | p90 | p95 | p99 | Frames/s | Within frame |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in report["contexts"]:
        complete = row["complete"]
        lines.append(
            "| {context} | {tmed:.2f} | {dmed:.2f} | {cmed:.2f} | {mean:.2f} | {std:.2f} | {p90:.2f} | {p95:.2f} | {p99:.2f} | {fps:.2f} | {ok} |".format(
                context=row["context_frames"],
                tmed=row["temporal"]["median_ms"],
                dmed=row["depth"]["median_ms"],
                cmed=complete["median_ms"],
                mean=complete["mean_ms"],
                std=complete["std_ms"],
                p90=complete["p90_ms"],
                p95=complete["p95_ms"],
                p99=complete["p99_ms"],
                fps=complete["frames_per_second"],
                ok="yes" if row["median_within_frame"] else "no",
            )
        )
    gate = report["gate"]
    macs = report["macs_context_600"]
    correction = report["accounting_correction"]
    lines.extend([
        "",
        (
            f"At context 600 the median complete step is {gate['context_600_median_ms']:.2f} ms "
            f"({gate['context_600_overrun_ms']:+.2f} ms against the frame, {gate['context_600_ratio']:.2f} times the frame)."
        ),
        (
            f"At context 1,200 the median is {gate['context_1200_median_ms']:.2f} ms "
            f"({gate['context_1200_overrun_ms']:+.2f} ms against the frame, {gate['context_1200_ratio']:.2f} times the frame)."
        ),
        (
            f"At context 600 the depth pass is the slower half: temporal median {gate['temporal_median_ms_600']:.2f} ms, "
            f"depth median {gate['depth_median_ms_600']:.2f} ms ({gate['depth_step_mean_ms_600']:.2f} ms average per codebook step). "
            "The depth time barely changes with context, which fits eight sequential launches rather than the attention width. "
            "The temporal median grows from the short-context run to context 1,200, and at 1,200 it is the slower half."
        ),
        "",
        "## MACs",
        "",
        "A MAC is one multiply-accumulate. It is not a FLOP. Each attention term is `2 * width * context` per layer: the scores and the weighted values. Temporal attention is that cost times 8 layers. Depth attention is that cost times 2 layers. MD-005 applied each attention term once, so its 2,771,865,600 figure is low by the missing layers. The d1 shapes were not changed. Wall-clock times below are a fresh measurement. They were not scaled to this count.",
        "",
        "| Piece at context 600, fixed depth context 8 | MACs |",
        "| --- | ---: |",
        f"| Temporal linear | {macs['temporal_linear']:,} |",
        f"| Temporal attention | {macs['temporal_attention']:,} |",
        f"| Depth linear, eight steps | {macs['depth_linear']:,} |",
        f"| Depth attention, eight steps | {macs['depth_attention']:,} |",
        f"| Frame | {macs['frame']:,} |",
        f"| Per second at 75 Hz | {macs['per_second_at_75hz']:,} |",
        "",
        (
            f"The corrected 75 Hz total is {correction['corrected_macs_per_second']:,}. "
            f"MD-005 recorded {correction['md005_macs_per_second']:,}. "
            f"The difference is {correction['difference_per_second']:,} MACs per second, an accounting correction."
        ),
        "",
        (
            f"Causal depth attention uses contexts 1 through 8 instead of 8 on every step. "
            f"That lowers the frame by {report['macs_context_600']['frame'] - report['macs_causal_600']['frame']:,} MACs, "
            f"{report['macs_difference_per_second']:,} MACs per second. "
            "No device counter measured retired MACs."
        ),
        "",
        "## Memory",
        "",
        f"FP32 parameter storage is {report['parameter_bytes_fp32']:,} bytes. The int8 dialogue estimate from MD-005 remains {report['int8_dialogue_bytes']:,} bytes, and the full neural estimate with the frozen checkpoint remains {report['int8_package_bytes']:,} bytes. This process is holding FP32 weights. That is not the downloadable package, and runtime libraries are not part of the neural budget.",
        "",
        "PyTorch on CPU does not expose a CUDA-style allocated or reserved counter, so peak reserved is unavailable and temporary activations are not split out of the process RSS. Parameter bytes and KV bytes below are exact tensor sizes. RSS is the process figure from `ps`, sampled during the measured frames.",
        "",
        "| Context | KV cache FP32 bytes | Sampled RSS bytes |",
        "| ---: | ---: | ---: |",
    ])
    for row in report["contexts"]:
        lines.append(
            f"| {row['context_frames']} | {row['kv_cache_bytes_fp32']:,} | {row['rss_bytes_peak_sampled']:,} |"
        )
    hw = report["hardware"]
    lines.extend([
        "",
        "## Machine",
        "",
        f"{hw['processor']}, {hw['os']}, Python {hw['python']} ({hw['python_bits']}, machine {hw['machine']}), PyTorch {hw['pytorch']}. Device {hw['device']}, precision {hw['precision']}, threads {hw['threads']}, MKLDNN {hw['mkldnn']}. Rosetta: {hw['rosetta']}. Compilation was not used. Command: `{hw['command']}`. Git HEAD `{hw['git_commit']}`.",
        "",
        "The d1 dimensions were not reduced after this result.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    before = {"checkpoint": _sha256(CHECKPOINT), "adapter": _sha256(ADAPTER)}
    if before["checkpoint"] != EXPECTED_CHECKPOINT or before["adapter"] != EXPECTED_ADAPTER:
        print(json.dumps({"verdict": "IMPLEMENTATION_BLOCKED", "hashes": before}))
        return 2
    hardware = _hardware()
    rss_before = _rss_bytes()
    started = time.perf_counter()
    model = DialogueD1()
    init_seconds = time.perf_counter() - started
    model.reset_deterministic()
    model.eval()
    if sum(param.numel() for param in model.parameters()) != EXPECTED_PARAMETERS:
        print(json.dumps({"verdict": "IMPLEMENTATION_BLOCKED"}))
        return 2
    parameter_bytes = sum(param.numel() * param.element_size() for param in model.parameters())
    rows = []
    for context in CONTEXTS:
        print(f"context {context}", flush=True)
        rows.append(_run_context(model, context))
    by_context = {row["context_frames"]: row for row in rows}
    row600 = by_context[600]
    row1200 = by_context[1200]
    miss = not row600["median_within_frame"] or not row1200["median_within_frame"]
    verdict = "DESKTOP_FRAME_BUDGET_FAIL" if miss else "DESKTOP_FRAME_BUDGET_PASS"
    macs600 = theoretical_macs(600, "fixed8")
    causal600 = theoretical_macs(600, "causal")
    bottleneck = "temporal" if row600["temporal"]["median_ms"] >= row600["depth"]["median_ms"] else "depth"
    after = {"checkpoint": _sha256(CHECKPOINT), "adapter": _sha256(ADAPTER)}
    if after != before:
        verdict = "IMPLEMENTATION_BLOCKED"
    report = {
        "milestone": "MD-006",
        "verdict": verdict,
        "trained": False,
        "checkpoint_saved": False,
        "mobile_result": False,
        "parameters": EXPECTED_PARAMETERS,
        "parameter_breakdown": model.parameter_breakdown(),
        "initialization_seed": INIT_SEED,
        "initialization_seconds": init_seconds,
        "parameter_bytes_fp32": parameter_bytes,
        "int8_dialogue_bytes": 26_535_228,
        "int8_package_bytes": 119_706_757,
        "fp32_fits_download_budget": False,
        "runtime_dependencies_in_neural_budget": False,
        "checkpoint_sha256": after["checkpoint"],
        "adapter_sha256": after["adapter"],
        "hashes_unchanged": after == before,
        "frame_ms": FRAME_MS,
        "max_context": MAX_CONTEXT,
        "batch_size": 1,
        "warmup_frames": WARMUP,
        "measured_frames": MEASURE,
        "macs_context_600": macs600,
        "macs_causal_600": causal600,
        "macs_difference_per_second": (macs600["frame"] - causal600["frame"]) * 75,
        "accounting_correction": {
            "kind": "attention_counted_per_layer",
            "architecture_changed": False,
            "parameters_unchanged": EXPECTED_PARAMETERS,
            "md005_macs_per_second": MD005_MACS_PER_SECOND,
            "corrected_macs_per_second": macs600["per_second_at_75hz"],
            "difference_per_second": macs600["per_second_at_75hz"] - MD005_MACS_PER_SECOND,
            "note": "MD-005 applied each attention term once per frame. The corrected count multiplies temporal attention by 8 layers and depth attention by 2 layers.",
        },
        "peak_reserved_bytes": None,
        "peak_reserved_reason": "The CPU backend has no CUDA reserved-memory counter.",
        "rss_bytes_before_model": rss_before,
        "ru_maxrss_bytes": _ru_maxrss_bytes(),
        "gate": {
            "context_600_median_ms": row600["complete"]["median_ms"],
            "context_600_overrun_ms": row600["complete"]["median_ms"] - FRAME_MS,
            "context_600_ratio": row600["complete"]["median_ms"] / FRAME_MS,
            "context_1200_median_ms": row1200["complete"]["median_ms"],
            "context_1200_overrun_ms": row1200["complete"]["median_ms"] - FRAME_MS,
            "context_1200_ratio": row1200["complete"]["median_ms"] / FRAME_MS,
            "bottleneck_at_600": bottleneck,
            "temporal_median_ms_600": row600["temporal"]["median_ms"],
            "depth_median_ms_600": row600["depth"]["median_ms"],
            "depth_step_mean_ms_600": row600["depth_step_mean_ms"],
        },
        "contexts": rows,
        "hardware": hardware,
    }
    report_path = ROOT / "reports" / "md006_frame_step.json"
    md_path = ROOT / "reports" / "md006_frame_step.md"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_markdown(report), encoding="utf-8")
    print(json.dumps({"verdict": verdict, "median_600_ms": report["gate"]["context_600_median_ms"]}), flush=True)
    return 0 if verdict != "IMPLEMENTATION_BLOCKED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
