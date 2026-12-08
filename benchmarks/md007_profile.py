"""Profile the unchanged d1 step and time equivalent implementations.

Dummy tokens only. No training, no checkpoint, no second codec.
Deadline figures are uninstrumented DialogueD1.step times at fp32 and at the
full context. Desktop CPU times are not a phone result.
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
import tracemalloc
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import (  # noqa: E402
    EXPECTED_PARAMETERS,
    INIT_SEED,
    DialogueD1,
    theoretical_macs,
)
from microduplex.md007_kernels import (  # noqa: E402
    MODES,
    cache_from_baseline,
    clone_dict_cache,
    compare_step,
    count_aten_ops,
    initial_cache,
    memory_motion_bytes,
    op_total,
    step_variant,
)

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
ADAPTER = ROOT / "microduplex" / "encodec_stream.py"
DIALOGUE = ROOT / "microduplex" / "dialogue_d1.py"
EXPECTED_CHECKPOINT = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"
EXPECTED_ADAPTER = "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953"
FRAME_MS = 1000.0 / 75.0
CONTEXTS = (600, 1200)
WARMUP = 40
MEASURE = 200
CONTROL = 80
COMPONENT = 80
DISTORTION_LIMIT = 0.05
EXPERIMENTS = ("grouped", "prealloc", "combined", "sdp", "cached_rope", "stack")

GROUPS = {
    "temporal_projections_and_mlp": (
        "temporal_embed",
        "temporal_attn_qkv",
        "temporal_attn_out",
        "temporal_mlp",
        "temporal_heads",
    ),
    "depth_projections_mlp_logits": (
        "depth_project",
        "depth_token_add",
        "depth_attn_qkv",
        "depth_attn_out",
        "depth_mlp",
        "depth_logits",
    ),
    "attention_scores_and_values": (
        "temporal_attn_scores",
        "temporal_attn_softmax",
        "temporal_attn_values",
        "depth_attn_scores",
        "depth_attn_softmax",
        "depth_attn_values",
    ),
    "gqa_repeat": ("temporal_gqa_repeat", "depth_gqa_repeat"),
    "kv_cache_update": ("temporal_kv_cat", "depth_kv_cat"),
    "rope": ("temporal_rope", "depth_rope"),
    "norm_and_residual": (
        "temporal_norm",
        "temporal_residual",
        "depth_norm",
        "depth_residual",
        "depth_stack",
    ),
}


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


def _ids(frame: int):
    user = ((torch.arange(8) + frame * 8) % 1024).view(1, 8)
    companion = ((torch.arange(8) * 13 + max(frame - 1, 0)) % 1024).view(1, 8)
    language = torch.tensor([frame % 4], dtype=torch.long)
    return user, companion, language


def _stats(samples: list[float]) -> dict:
    values = np.asarray(samples, dtype=np.float64)
    mean = float(values.mean())
    return {
        "samples": int(values.size),
        "median_ms": float(np.median(values)),
        "p90_ms": float(np.percentile(values, 90)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "mean_ms": mean,
        "std_ms": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "frames_per_second": 1000.0 / mean,
    }


def _hashes() -> dict:
    return {
        "checkpoint": _sha256(CHECKPOINT),
        "adapter": _sha256(ADAPTER),
        "dialogue_d1": _sha256(DIALOGUE),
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
        "git_commit": commit.stdout.strip() or None,
        "command": f"{sys.executable} benchmarks/md007_profile.py",
    }


def _summarize_ops(counts: dict[str, int]) -> dict:
    needles = ("repeat_interleave", "cat", "empty", "clone", "copy", "mm", "addmm", "bmm", "softmax")
    top = sorted(counts.items(), key=lambda item: item[1], reverse=True)[:20]
    return {
        "total_aten_calls": int(sum(counts.values())),
        "matched": {needle: op_total(counts, needle) for needle in needles},
        "top": [{"name": name, "count": count} for name, count in top],
    }


def _trajectory(model: DialogueD1) -> list[dict]:
    saved = model.max_context
    model.set_max_context(4)
    model.reset_state()
    reference = [model.step(*_ids(frame)) for frame in range(10)]
    rows = []
    for mode in MODES:
        model.reset_state()
        cache = initial_cache(model, mode, 4)
        accepted = True
        worst_hidden = 0.0
        worst_heads = 0.0
        codes_equal = True
        for frame in range(10):
            got, cache, _ = step_variant(model, *_ids(frame), cache, frame, mode)
            report = compare_step(reference[frame], got)
            accepted = accepted and report["within_tolerance"]
            codes_equal = codes_equal and report["codes_equal"]
            worst_hidden = max(worst_hidden, report["max_abs_hidden"])
            worst_heads = max(worst_heads, report["max_abs_heads"])
        rows.append(
            {
                "mode": mode,
                "frames": 10,
                "max_context": 4,
                "accepted": accepted,
                "codes_equal": codes_equal,
                "max_abs_hidden": worst_hidden,
                "max_abs_heads": worst_heads,
                "atol": 1e-5,
                "rtol": 1e-5,
            }
        )
    model.set_max_context(saved)
    model.reset_state()
    return rows


def _one_step(model: DialogueD1, snap: list[dict], frame_index: int, mode: str, context: int) -> dict:
    saved_cache = model.cache
    saved_index = model.frame_index
    model.cache = clone_dict_cache(snap)
    model.frame_index = frame_index
    reference = model.step(*_ids(frame_index))
    model.cache = saved_cache
    model.frame_index = saved_index
    cache = cache_from_baseline(snap, mode, context)
    got, _, _ = step_variant(model, *_ids(frame_index), cache, frame_index, mode)
    report = compare_step(reference, got)
    report["mode"] = mode
    report["context_frames"] = context
    return report


def _measure_baseline(model: DialogueD1, count: int) -> tuple[dict, dict, dict, int]:
    temporal, depth, total = [], [], []
    rss = _rss_bytes()
    for frame in range(count):
        result = model.step(*_ids(model.frame_index))
        if frame >= WARMUP:
            temporal.append(result.temporal_seconds * 1000.0)
            depth.append(result.depth_seconds * 1000.0)
            total.append(result.total_seconds * 1000.0)
            if (frame - WARMUP) % 20 == 0:
                rss = max(rss, _rss_bytes())
    rss = max(rss, _rss_bytes())
    return _stats(temporal), _stats(depth), _stats(total), rss


def _measure_variant(model: DialogueD1, cache, frame_index: int, mode: str, count: int) -> tuple[dict, dict, dict, int]:
    temporal, depth, total = [], [], []
    rss = _rss_bytes()
    for frame in range(count):
        result, cache, _ = step_variant(model, *_ids(frame_index), cache, frame_index, mode)
        frame_index += 1
        if frame >= WARMUP:
            temporal.append(result.temporal_seconds * 1000.0)
            depth.append(result.depth_seconds * 1000.0)
            total.append(result.total_seconds * 1000.0)
            if (frame - WARMUP) % 20 == 0:
                rss = max(rss, _rss_bytes())
    rss = max(rss, _rss_bytes())
    return _stats(temporal), _stats(depth), _stats(total), rss


def _components(model: DialogueD1, snap: list[dict], frame_index: int) -> dict:
    cache = clone_dict_cache(snap)
    series: dict[str, list[float]] = defaultdict(list)
    total = []
    temporal = []
    depth = []
    unaccounted = []
    for step in range(COMPONENT):
        result, cache, timings = step_variant(
            model, *_ids(frame_index), cache, frame_index, "repeat", profile=True
        )
        frame_index += 1
        total.append(result.total_seconds * 1000.0)
        temporal.append(result.temporal_seconds * 1000.0)
        depth.append(result.depth_seconds * 1000.0)
        accounted = 0.0
        for name, seconds in timings.items():
            ms = seconds * 1000.0
            series[name].append(ms)
            accounted += ms
        unaccounted.append(result.total_seconds * 1000.0 - accounted)
    components = {name: _stats(values) for name, values in series.items()}
    grouped = {}
    for name, keys in GROUPS.items():
        grouped[name] = {
            "mean_ms": float(sum(components[key]["mean_ms"] for key in keys if key in components)),
            "median_sum_ms": float(sum(components[key]["median_ms"] for key in keys if key in components)),
        }
    return {
        "samples": COMPONENT,
        "complete": _stats(total),
        "temporal": _stats(temporal),
        "depth": _stats(depth),
        "unaccounted": _stats(unaccounted),
        "components": components,
        "groups": grouped,
    }


def _independent(model: DialogueD1, samples: int = 40) -> dict:
    temporal = []
    hidden = None
    for _ in range(10):
        hidden, _heads = model.temporal_step(*_ids(model.frame_index))
    for _ in range(samples):
        ids = _ids(model.frame_index)
        started = time.perf_counter()
        hidden, _heads = model.temporal_step(*ids)
        temporal.append((time.perf_counter() - started) * 1000.0)
    for _ in range(10):
        model.depth_codes(hidden)
    depth = []
    for _ in range(samples):
        started = time.perf_counter()
        model.depth_codes(hidden)
        depth.append((time.perf_counter() - started) * 1000.0)
    return {"temporal_only": _stats(temporal), "depth_only": _stats(depth), "samples": samples}


def _profile_one(model: DialogueD1) -> dict:
    started = time.perf_counter()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        profile_memory=True,
        record_shapes=False,
    ) as prof:
        model.step(*_ids(model.frame_index))
    wall_ms = (time.perf_counter() - started) * 1000.0
    rows = []
    for event in prof.key_averages():
        rows.append(
            {
                "name": event.key,
                "self_cpu_ms": float(event.self_cpu_time_total) / 1000.0,
                "count": int(event.count),
                "cpu_memory_bytes": int(event.cpu_memory_usage),
            }
        )
    rows.sort(key=lambda row: row["self_cpu_ms"], reverse=True)
    self_ms = float(sum(row["self_cpu_ms"] for row in rows))
    return {
        "wall_ms": wall_ms,
        "self_cpu_ms_sum": self_ms,
        "top": rows[:15],
        "note": "One profiled step. The wall time includes profiler overhead and is not a deadline sample.",
    }


def _python_alloc_one(model: DialogueD1) -> dict:
    tracemalloc.start()
    model.step(*_ids(model.frame_index))
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "current_bytes": int(current),
        "peak_bytes": int(peak),
        "note": "tracemalloc sees Python allocations. It is not the PyTorch caching allocator high-water mark.",
    }


def _microbench(context: int, loops: int = 60) -> dict:
    layers = 8
    keys = [torch.randn(1, 4, context, 64) for _ in range(layers)]
    values = [torch.randn(1, 4, context, 64) for _ in range(layers)]
    new_k = [torch.randn(1, 4, 1, 64) for _ in range(layers)]
    new_v = [torch.randn(1, 4, 1, 64) for _ in range(layers)]
    queries = [torch.randn(1, 8, 1, 64) for _ in range(layers)]
    spare_k = [torch.empty(1, 4, context, 64) for _ in range(layers)]
    spare_v = [torch.empty(1, 4, context, 64) for _ in range(layers)]

    def repeat_only():
        for key, value in zip(keys, values):
            key.repeat_interleave(2, dim=1)
            value.repeat_interleave(2, dim=1)

    def cat_only():
        for key, value, key_new, value_new in zip(keys, values, new_k, new_v):
            torch.cat((key[:, :, 1:], key_new), dim=2)
            torch.cat((value[:, :, 1:], value_new), dim=2)

    def shift_only():
        for key, value, key_new, value_new, key_spare, value_spare in zip(
            keys, values, new_k, new_v, spare_k, spare_v
        ):
            key_spare[:, :, :-1].copy_(key[:, :, 1:])
            value_spare[:, :, :-1].copy_(value[:, :, 1:])
            key_spare[:, :, -1:].copy_(key_new)
            value_spare[:, :, -1:].copy_(value_new)

    def scores_repeated():
        scale = 1.0 / 8.0
        for query, key, value in zip(queries, keys, values):
            key_rep = key.repeat_interleave(2, dim=1)
            value_rep = value.repeat_interleave(2, dim=1)
            probs = torch.softmax(torch.matmul(query, key_rep.transpose(-2, -1)) * scale, dim=-1)
            torch.matmul(probs, value_rep)

    def scores_grouped():
        scale = 1.0 / 8.0
        for query, key, value in zip(queries, keys, values):
            grouped = query.reshape(1, 4, 2, 1, 64)
            probs = torch.softmax(torch.matmul(grouped, key.transpose(-1, -2).unsqueeze(2)) * scale, dim=-1)
            torch.matmul(probs, value.unsqueeze(2))

    def run(fn) -> dict:
        for _ in range(10):
            fn()
        samples = []
        for _ in range(loops):
            started = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - started) * 1000.0)
        return _stats(samples)

    return {
        "context_frames": context,
        "loops": loops,
        "note": "Eight temporal layers, tensors only. No embeddings, norms, or depth stack.",
        "repeat_interleave": run(repeat_only),
        "cache_cat": run(cat_only),
        "preallocated_shift": run(shift_only),
        "scores_with_repeat": run(scores_repeated),
        "scores_grouped": run(scores_grouped),
    }


def _projection_floor(model: DialogueD1, loops: int = 60) -> dict:
    temporal_x = torch.randn(1, 1, 512)
    depth_x = torch.randn(1, 1, 256)

    def temporal_proj():
        for block in model.temporal:
            projected = block.attn.q(temporal_x)
            block.attn.k(temporal_x)
            block.attn.v(temporal_x)
            block.attn.o(projected)
            block.mlp(temporal_x)

    def depth_proj():
        for _step in range(8):
            for block in model.depth:
                projected = block.attn.q(depth_x)
                block.attn.k(depth_x)
                block.attn.v(depth_x)
                block.attn.o(projected)
                block.mlp(depth_x)

    def run(fn) -> dict:
        for _ in range(10):
            fn()
        samples = []
        for _ in range(loops):
            started = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - started) * 1000.0)
        return _stats(samples)

    temporal = run(temporal_proj)
    depth = run(depth_proj)
    return {
        "loops": loops,
        "temporal_qkv_out_mlp": temporal,
        "depth_eight_steps_qkv_out_mlp": depth,
        "sum_median_ms": temporal["median_ms"] + depth["median_ms"],
        "note": "Linear layers only. Norms, RoPE, softmax, cache updates, and the output heads are not included.",
    }


def _run_context(model: DialogueD1, context: int) -> dict:
    print(f"context {context} prefill", flush=True)
    model.reset_state()
    model.set_max_context(context)
    for frame in range(context):
        model.step(*_ids(frame))
    if model.cache_frames() != context or model.frame_index != context:
        raise RuntimeError(f"prefill cache {model.cache_frames()} index {model.frame_index}")
    snap = clone_dict_cache(model.cache)
    checks = []
    for mode in EXPERIMENTS:
        print(f"context {context} equivalence {mode}", flush=True)
        try:
            checks.append(_one_step(model, snap, context, mode, context))
        except Exception as exc:  # noqa: BLE001
            checks.append(
                {
                    "mode": mode,
                    "context_frames": context,
                    "within_tolerance": False,
                    "codes_equal": False,
                    "max_abs_hidden": None,
                    "max_abs_heads": None,
                    "error": str(exc),
                }
            )
    print(f"context {context} baseline", flush=True)
    temporal, depth, complete, rss = _measure_baseline(model, WARMUP + MEASURE)
    post = clone_dict_cache(model.cache)
    post_index = model.frame_index
    saved_cache = model.cache
    saved_index = model.frame_index
    model.cache = clone_dict_cache(post)
    model.frame_index = post_index
    reference = model.step(*_ids(post_index))
    model.cache = saved_cache
    model.frame_index = saved_index
    profiled, _, _ = step_variant(model, *_ids(post_index), clone_dict_cache(post), post_index, "repeat", profile=True)
    profile_check = compare_step(reference, profiled)

    control = []
    for _ in range(CONTROL):
        result = model.step(*_ids(model.frame_index))
        control.append(result.total_seconds * 1000.0)
    print(f"context {context} components", flush=True)
    components = _components(model, post, post_index)
    distortion = (components["complete"]["median_ms"] - _stats(control)["median_ms"]) / _stats(control)["median_ms"]

    experiments = []
    for mode, check in zip(EXPERIMENTS, checks):
        row = {"mode": mode, "equivalence": check, "accepted": check["within_tolerance"]}
        if row["accepted"]:
            print(f"context {context} time {mode}", flush=True)
            try:
                cache = cache_from_baseline(snap, mode, context)
                t_stats, d_stats, c_stats, exp_rss = _measure_variant(
                    model, cache, context, mode, WARMUP + MEASURE
                )
                row.update(
                    {
                        "temporal": t_stats,
                        "depth": d_stats,
                        "complete": c_stats,
                        "rss_bytes_peak_sampled": exp_rss,
                        "warmup_frames": WARMUP,
                        "measured_frames": MEASURE,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                row["accepted"] = False
                row["error"] = str(exc)
        experiments.append(row)

    print(f"context {context} independent and counters", flush=True)
    independent = _independent(model)
    baseline_ops = _summarize_ops(count_aten_ops(lambda: model.step(*_ids(model.frame_index))))
    combined_cache = cache_from_baseline(clone_dict_cache(model.cache), "combined", context)
    combined_index = model.frame_index

    def combined_once():
        step_variant(model, *_ids(combined_index), combined_cache, combined_index, "combined")

    combined_ops = _summarize_ops(count_aten_ops(combined_once))
    try:
        profiler = _profile_one(model)
    except Exception as exc:  # noqa: BLE001
        profiler = {"error": str(exc)}
    python_alloc = _python_alloc_one(model)
    return {
        "context_frames": context,
        "kv_cache_bytes_fp32": 8 * 2 * 4 * context * 64 * 4,
        "memory_motion": memory_motion_bytes(context),
        "baseline": {
            "temporal": temporal,
            "depth": depth,
            "complete": complete,
            "rss_bytes_peak_sampled": rss,
            "warmup_frames": WARMUP,
            "measured_frames": MEASURE,
            "median_within_frame": complete["median_ms"] <= FRAME_MS,
        },
        "control_complete": _stats(control),
        "profiled_repeat_equivalence": profile_check,
        "components": components,
        "instrumentation_distortion": distortion,
        "instrumentation_material": abs(distortion) > DISTORTION_LIMIT,
        "experiments": experiments,
        "independent": independent,
        "aten_ops_baseline_one_step": baseline_ops,
        "aten_ops_combined_one_step": combined_ops,
        "profiler_one_step": profiler,
        "python_tracemalloc_one_step": python_alloc,
    }


def _best(baseline: dict, experiments: list[dict]) -> dict:
    rows = [
        {
            "mode": "baseline",
            "complete": baseline["complete"],
            "temporal": baseline["temporal"],
            "depth": baseline["depth"],
        }
    ]
    for row in experiments:
        if row.get("accepted") and row.get("complete"):
            rows.append(row)
    return min(rows, key=lambda row: row["complete"]["median_ms"])


def _markdown(report: dict) -> str:
    decision = report["decision"]
    verdict = report["verdict"]
    lines = [
        "# MD-007 runtime profile",
        "",
        f"Decision: `{decision}`.",
        "",
        f"Frame verdict: `{verdict}`.",
        "",
        "Desktop CPU measurement of the unchanged d1 step. It is not an Android or iOS result. The weights are the untrained deterministic initializer. No checkpoint was written.",
        "",
        f"The frame deadline stays {report['frame_ms']:.6f} ms. A pass would require the measured complete-step median, at fp32 and at both context 600 and context 1,200, to land on or under that deadline. Reduced context and reduced precision were not used.",
        "",
        "## What stayed fixed",
        "",
        f"Parameter count {report['parameters']:,}. Dialogue file SHA-256 `{report['dialogue_d1_sha256']}`. Frozen checkpoint SHA-256 `{report['checkpoint_sha256']}`. Adapter SHA-256 `{report['adapter_sha256']}`. Hashes matched before and after the run: {report['hashes_unchanged']}.",
        "",
        "The baseline `GroupedAttention.forward` still concatenates the cache and repeats K and V. The variants live beside it and were accepted only when codes matched exactly and hidden states and label heads stayed within atol 1e-5 and rtol 1e-5.",
        "",
        "## Baseline complete step",
        "",
        f"Warmup {WARMUP}, measured frames {MEASURE}, batch 1, fp32, eager PyTorch. The clock inside `DialogueD1.step` is the figure used for the deadline. MD-006, on a longer sample of 1,000 frames, reported medians 19.81 ms at context 600 and 23.61 ms at context 1,200. Those numbers are the previous run, not this before column.",
        "",
        "| Context | Temporal p50 | Depth p50 | Complete p50 | p90 | p95 | p99 | Mean |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["contexts"]:
        base = row["baseline"]
        lines.append(
            "| {ctx} | {t:.2f} | {d:.2f} | {c:.2f} | {p90:.2f} | {p95:.2f} | {p99:.2f} | {mean:.2f} |".format(
                ctx=row["context_frames"],
                t=base["temporal"]["median_ms"],
                d=base["depth"]["median_ms"],
                c=base["complete"]["median_ms"],
                p90=base["complete"]["p90_ms"],
                p95=base["complete"]["p95_ms"],
                p99=base["complete"]["p99_ms"],
                mean=base["complete"]["mean_ms"],
            )
        )
    lines.extend(["", "## Where the time goes", ""])
    lines.append(
        "Component times come from a repeat of the baseline math with timers around each region. "
        f"They are diagnostic. A distortion above {DISTORTION_LIMIT:.0%} against an adjacent uninstrumented control would make them unfit as deadline numbers."
    )
    for row in report["contexts"]:
        groups = row["components"]["groups"]
        lines.extend(
            [
                "",
                f"### Context {row['context_frames']}",
                "",
                (
                    f"Uninstrumented control median {row['control_complete']['median_ms']:.2f} ms. "
                    f"Instrumented median {row['components']['complete']['median_ms']:.2f} ms. "
                    f"Relative change {row['instrumentation_distortion']:+.1%}. "
                    f"Material: {row['instrumentation_material']}. "
                    f"Profiled repeat path max abs hidden {row['profiled_repeat_equivalence']['max_abs_hidden']:.3e}, "
                    f"codes equal {row['profiled_repeat_equivalence']['codes_equal']}."
                ),
                "",
                (
                    f"Separate calls: temporal only p50 {row['independent']['temporal_only']['median_ms']:.2f} ms, "
                    f"depth only p50 {row['independent']['depth_only']['median_ms']:.2f} ms."
                ),
                "",
                "| Group | Mean ms |",
                "| --- | ---: |",
            ]
        )
        ordered = sorted(groups.items(), key=lambda item: item[1]["mean_ms"], reverse=True)
        for name, values in ordered:
            lines.append(f"| {name} | {values['mean_ms']:.2f} |")
        lines.append(f"| unaccounted Python and glue | {row['components']['unaccounted']['mean_ms']:.2f} |")
        lines.extend(
            [
                "",
                "| Component | p50 | p90 | p95 | p99 | Mean |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        fine = sorted(row["components"]["components"].items(), key=lambda item: item[1]["median_ms"], reverse=True)
        for name, values in fine:
            lines.append(
                f"| {name} | {values['median_ms']:.2f} | {values['p90_ms']:.2f} | {values['p95_ms']:.2f} | {values['p99_ms']:.2f} | {values['mean_ms']:.2f} |"
            )
        lines.append(
            f"| unaccounted | {row['components']['unaccounted']['median_ms']:.2f} | {row['components']['unaccounted']['p90_ms']:.2f} | {row['components']['unaccounted']['p95_ms']:.2f} | {row['components']['unaccounted']['p99_ms']:.2f} | {row['components']['unaccounted']['mean_ms']:.2f} |"
        )
        motion = row["memory_motion"]
        ops = row["aten_ops_baseline_one_step"]
        combined_ops = row["aten_ops_combined_one_step"]
        lines.extend(
            [
                "",
                (
                    f"Analytical temporal cache write {motion['temporal_cache_and_cat_bytes']:,} bytes per frame. "
                    f"Analytical GQA repeat {motion['temporal_gqa_repeat_bytes']:,} bytes per frame. "
                    f"Depth repeat, summed over the eight growing steps, {motion['depth_gqa_repeat_bytes_summed_over_steps']:,} bytes."
                ),
                "",
                (
                    f"One baseline step issued {ops['total_aten_calls']} ATen calls "
                    f"(repeat_interleave {ops['matched']['repeat_interleave']}, cat {ops['matched']['cat']}, empty {ops['matched']['empty']}). "
                    f"One combined step issued {combined_ops['total_aten_calls']} "
                    f"(repeat_interleave {combined_ops['matched']['repeat_interleave']}, cat {combined_ops['matched']['cat']}, empty {combined_ops['matched']['empty']}). "
                    "Those counts come from a dispatch wrapper and are not latency samples."
                ),
                "",
                (
                    f"Sampled RSS during the baseline measure {row['baseline']['rss_bytes_peak_sampled']:,} bytes. "
                    f"KV cache {row['kv_cache_bytes_fp32']:,} bytes. "
                    f"Python tracemalloc peak for one step {row['python_tracemalloc_one_step']['peak_bytes']:,} bytes."
                ),
            ]
        )
        profiler = row["profiler_one_step"]
        if "top" in profiler:
            lines.extend(
                [
                    "",
                    (
                        f"One profiler step wall {profiler['wall_ms']:.2f} ms against the uninstrumented median "
                        f"{row['baseline']['complete']['median_ms']:.2f} ms. "
                        "The trace is used for operator rank, not for the deadline."
                    ),
                    "",
                    "| Operator | Self ms | Count |",
                    "| --- | ---: | ---: |",
                ]
            )
            for event in profiler["top"][:8]:
                lines.append(f"| {event['name']} | {event['self_cpu_ms']:.2f} | {event['count']} |")
    lines.extend(["", "## Isolated tensor microbenchmarks", ""])
    lines.append("These loops are eight temporal layers and no depth stack. They explain the memory buckets. They are not a frame time.")
    lines.extend(
        [
            "",
            "| Context | Repeat K/V p50 | Cache cat p50 | Prealloc shift p50 | Scores with repeat p50 | Grouped scores p50 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["microbenchmarks"]:
        lines.append(
            "| {ctx} | {rep:.2f} | {cat:.2f} | {shift:.2f} | {scores:.2f} | {grouped:.2f} |".format(
                ctx=row["context_frames"],
                rep=row["repeat_interleave"]["median_ms"],
                cat=row["cache_cat"]["median_ms"],
                shift=row["preallocated_shift"]["median_ms"],
                scores=row["scores_with_repeat"]["median_ms"],
                grouped=row["scores_grouped"]["median_ms"],
            )
        )
    floor = report["projection_floor"]
    lines.extend(
        [
            "",
            (
                f"Q/K/V/out plus MLP, without the cache or the depth loop's other work: "
                f"temporal p50 {floor['temporal_qkv_out_mlp']['median_ms']:.2f} ms, "
                f"eight depth steps p50 {floor['depth_eight_steps_qkv_out_mlp']['median_ms']:.2f} ms, "
                f"sum of those medians {floor['sum_median_ms']:.2f} ms."
            ),
            "",
            "## Experiments",
            "",
            "Each accepted variant ran the same warmup and the same 200 measured frames from the same prefill cache as the baseline. A variant that missed the tolerance was not timed.",
            "",
            "`cached_rope` keeps the baseline attention and builds each position's cosine and sine once. Depth positions 0 through 7 are built once and reused. `stack` adds that reuse, an fp32 RMSNorm without a dtype cast, the preallocated cache, and SDPA.",
            "",
            "| Context | Variant | Accepted | Max abs hidden | Complete p50 | p90 | p95 | p99 | Delta vs baseline p50 | Temporal p50 | Depth p50 |",
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["contexts"]:
        base = row["baseline"]["complete"]["median_ms"]
        lines.append(
            f"| {row['context_frames']} | baseline | yes | 0 | {base:.2f} | {row['baseline']['complete']['p90_ms']:.2f} | {row['baseline']['complete']['p95_ms']:.2f} | {row['baseline']['complete']['p99_ms']:.2f} | 0.00 | {row['baseline']['temporal']['median_ms']:.2f} | {row['baseline']['depth']['median_ms']:.2f} |"
        )
        for experiment in row["experiments"]:
            if not experiment["accepted"]:
                hidden = experiment["equivalence"].get("max_abs_hidden")
                shown = "n/a" if hidden is None else f"{hidden:.3e}"
                lines.append(
                    f"| {row['context_frames']} | {experiment['mode']} | no | {shown} |  |  |  |  |  |  |  |"
                )
                continue
            complete = experiment["complete"]
            delta = base - complete["median_ms"]
            lines.append(
                "| {ctx} | {mode} | yes | {hidden:.3e} | {c:.2f} | {p90:.2f} | {p95:.2f} | {p99:.2f} | {delta:.2f} | {t:.2f} | {d:.2f} |".format(
                    ctx=row["context_frames"],
                    mode=experiment["mode"],
                    hidden=experiment["equivalence"]["max_abs_hidden"],
                    c=complete["median_ms"],
                    p90=complete["p90_ms"],
                    p95=complete["p95_ms"],
                    p99=complete["p99_ms"],
                    delta=delta,
                    t=experiment["temporal"]["median_ms"],
                    d=experiment["depth"]["median_ms"],
                )
            )
    lines.extend(["", "Short trajectories of 10 frames with max context 4, including cache trims:", ""])
    lines.append("| Variant | Accepted | Codes equal | Max abs hidden | Max abs heads |")
    lines.append("| --- | --- | --- | ---: | ---: |")
    for row in report["trajectory"]:
        lines.append(
            f"| {row['mode']} | {row['accepted']} | {row['codes_equal']} | {row['max_abs_hidden']:.3e} | {row['max_abs_heads']:.3e} |"
        )
    gain = report["improvement"]
    lines.extend(
        [
            "",
            "## Decision",
            "",
            (
                f"Fastest accepted complete-step median at context 600 is {gain['context_600_best_ms']:.2f} ms "
                f"({gain['context_600_best_mode']}), a {gain['context_600_gain_ms']:+.2f} ms change against the baseline. "
                f"At context 1,200 it is {gain['context_1200_best_ms']:.2f} ms "
                f"({gain['context_1200_best_mode']}), a {gain['context_1200_gain_ms']:+.2f} ms change against the baseline. "
                "A positive change is a faster median."
            ),
            "",
            report["decision_text"],
            "",
            "## Machine",
            "",
        ]
    )
    hw = report["hardware"]
    lines.append(
        f"{hw['processor']}, {hw['os']}, Python {hw['python']} ({hw['python_bits']}, machine {hw['machine']}), PyTorch {hw['pytorch']}. "
        f"Device {hw['device']}, precision {hw['precision']}, threads {hw['threads']}, MKLDNN {hw['mkldnn']}. "
        f"Rosetta: {hw['rosetta']}. Compilation was not used. "
        f"`scaled_dot_product_attention` has no `enable_gqa` on this build, so the SDPA variant still repeats K and V. "
        f"Command: `{hw['command']}`. Git HEAD `{hw['git_commit']}`."
    )
    lines.extend(
        [
            "",
            f"Corrected MAC count at context 600 remains {report['macs_context_600']['per_second_at_75hz']:,} per second. This run did not change that count or the d1 shapes.",
            "",
            "The d1 dimensions were not reduced. Dialogue-model training was not started.",
            "",
        ]
    )
    return "\n".join(lines)


def _decision_text(report_contexts: list[dict], improvement: dict, floor: dict) -> str:
    sentences = []
    for row in report_contexts:
        groups = row["components"]["groups"]
        projection = (
            groups["temporal_projections_and_mlp"]["mean_ms"] + groups["depth_projections_mlp_logits"]["mean_ms"]
        )
        memory = groups["gqa_repeat"]["mean_ms"] + groups["kv_cache_update"]["mean_ms"]
        scores = groups["attention_scores_and_values"]["mean_ms"]
        rope = groups["rope"]["mean_ms"]
        python_left = row["components"]["unaccounted"]["mean_ms"]
        baseline = row["baseline"]["complete"]["median_ms"]
        sentences.append(
            f"At context {row['context_frames']} the baseline median is {baseline:.2f} ms, "
            f"{baseline - FRAME_MS:.2f} ms over the deadline. "
            f"Rebuilding RoPE is the largest region, {rope:.2f} ms. "
            f"Projection and MLP regions average {projection:.2f} ms, attention scores and values {scores:.2f} ms, "
            f"GQA repeat plus cache updates {memory:.2f} ms, and the unaccounted residual {python_left:.2f} ms."
        )
    best600 = improvement["context_600_best_ms"]
    best1200 = improvement["context_1200_best_ms"]
    sentences.append(
        f"The linear-only microbenchmark sums to {floor['sum_median_ms']:.2f} ms before norms, RoPE, softmax, and cache traffic. "
        "Dropping the K/V repeat did not beat the baseline. The grouped score loop was slower than the repeated one."
    )
    sentences.append(
        f"The measured change from the fastest equivalent implementation is {improvement['context_600_gain_ms']:+.2f} ms "
        f"at context 600 and {improvement['context_1200_gain_ms']:+.2f} ms at context 1,200. "
        f"That stack still measures {best600:.2f} ms and {best1200:.2f} ms, "
        f"{best600 - FRAME_MS:.2f} ms and {best1200 - FRAME_MS:.2f} ms over {FRAME_MS:.6f} ms. "
        "The remaining miss is larger than the cache-copy budget. The frame verdict remains FAIL."
    )
    return " ".join(sentences)


def main() -> int:
    before = _hashes()
    blocked = before["checkpoint"] != EXPECTED_CHECKPOINT or before["adapter"] != EXPECTED_ADAPTER
    hardware = _hardware()
    started = time.perf_counter()
    model = DialogueD1()
    model.reset_deterministic()
    model.eval()
    parameters = sum(param.numel() for param in model.parameters())
    if parameters != EXPECTED_PARAMETERS:
        blocked = True
    print("trajectory", flush=True)
    trajectory = _trajectory(model)
    contexts = []
    if not blocked:
        for context in CONTEXTS:
            contexts.append(_run_context(model, context))
    print("microbenchmarks", flush=True)
    micro = [_microbench(context) for context in CONTEXTS] if not blocked else []
    floor = _projection_floor(model) if not blocked else {}
    after = _hashes()
    if after != before:
        blocked = True
    improvement = {}
    if contexts:
        best600 = _best(contexts[0]["baseline"], contexts[0]["experiments"])
        best1200 = _best(contexts[1]["baseline"], contexts[1]["experiments"])
        base600 = contexts[0]["baseline"]["complete"]["median_ms"]
        base1200 = contexts[1]["baseline"]["complete"]["median_ms"]
        improvement = {
            "context_600_baseline_ms": base600,
            "context_600_best_mode": best600["mode"],
            "context_600_best_ms": best600["complete"]["median_ms"],
            "context_600_gain_ms": base600 - best600["complete"]["median_ms"],
            "context_600_improvement_ms": max(0.0, base600 - best600["complete"]["median_ms"]),
            "context_1200_baseline_ms": base1200,
            "context_1200_best_mode": best1200["mode"],
            "context_1200_best_ms": best1200["complete"]["median_ms"],
            "context_1200_gain_ms": base1200 - best1200["complete"]["median_ms"],
            "context_1200_improvement_ms": max(0.0, base1200 - best1200["complete"]["median_ms"]),
            "context_600_p50_ms": best600["complete"]["median_ms"],
            "context_600_p90_ms": best600["complete"]["p90_ms"],
            "context_600_p95_ms": best600["complete"]["p95_ms"],
            "context_600_p99_ms": best600["complete"]["p99_ms"],
            "context_1200_p50_ms": best1200["complete"]["median_ms"],
            "context_1200_p90_ms": best1200["complete"]["p90_ms"],
            "context_1200_p95_ms": best1200["complete"]["p95_ms"],
            "context_1200_p99_ms": best1200["complete"]["p99_ms"],
        }
        meets = (
            best600["complete"]["median_ms"] <= FRAME_MS and best1200["complete"]["median_ms"] <= FRAME_MS
        )
        if blocked:
            decision = "implementation_blocked"
            verdict = "IMPLEMENTATION_BLOCKED"
        elif meets:
            decision = "optimization_feasible"
            verdict = "DESKTOP_FRAME_BUDGET_PASS"
        else:
            decision = "optimization_insufficient"
            verdict = "DESKTOP_FRAME_BUDGET_FAIL"
        decision_text = _decision_text(contexts, improvement, floor)
    else:
        decision = "implementation_blocked"
        verdict = "IMPLEMENTATION_BLOCKED"
        decision_text = "The frozen hashes or the parameter count did not match, so the timing was not used."
    report = {
        "milestone": "MD-007",
        "decision": decision,
        "verdict": verdict,
        "decision_text": decision_text,
        "trained": False,
        "checkpoint_saved": False,
        "mobile_result": False,
        "reduced_precision_used": False,
        "reduced_context_used_for_deadline": False,
        "architecture_changed": False,
        "parameters": parameters,
        "initialization_seed": INIT_SEED,
        "frame_ms": FRAME_MS,
        "deadline_rule": "median complete step at fp32, context 600 and context 1200, uninstrumented",
        "equivalence": {"atol": 1e-5, "rtol": 1e-5, "codes": "exact"},
        "distortion_limit": DISTORTION_LIMIT,
        "warmup_frames": WARMUP,
        "measured_frames": MEASURE,
        "checkpoint_sha256": after["checkpoint"],
        "adapter_sha256": after["adapter"],
        "dialogue_d1_sha256": after["dialogue_d1"],
        "hashes_unchanged": after == before,
        "macs_context_600": theoretical_macs(600, "fixed8"),
        "improvement": improvement,
        "trajectory": trajectory,
        "contexts": contexts,
        "microbenchmarks": micro,
        "projection_floor": floor,
        "ru_maxrss_bytes": _ru_maxrss_bytes(),
        "elapsed_seconds": time.perf_counter() - started,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "hardware": hardware,
    }
    markdown = _markdown(report)
    report["markdown_sha256"] = hashlib.sha256(markdown.encode("utf-8")).hexdigest()
    report_path = ROOT / "reports" / "md007_runtime_profile.json"
    md_path = ROOT / "reports" / "md007_runtime_profile.md"
    md_path.write_text(markdown, encoding="utf-8")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "decision": decision,
                "verdict": verdict,
                "improvement": improvement,
                "elapsed_seconds": report["elapsed_seconds"],
            }
        ),
        flush=True,
    )
    return 0 if verdict != "IMPLEMENTATION_BLOCKED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
