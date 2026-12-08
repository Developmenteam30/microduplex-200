"""One MD-012 stability cell. Prints JSON. Does not train or edit frozen files."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.live_pipeline import HOP, StreamingDecoder, StreamingEncoder, load_frozen_codec  # noqa: E402
from microduplex.md007_kernels import RopeTables, initial_cache, rope_tables, step_variant  # noqa: E402
from microduplex.md011_experimental import CANDIDATE_B, CANDIDATE_C, ExperimentalDialogue  # noqa: E402

WARMUP = 30
MEASURE = 200


def _install_rope() -> None:
    def _build(self, frame_index: int):
        positions = torch.tensor([frame_index], dtype=torch.long, device=self.inv.device)
        angles = positions.to(dtype=torch.float32)[:, None] * self.inv[None, :]
        cos = angles.cos().to(dtype=torch.float32)[None, None, :, :]
        sin = angles.sin().to(dtype=torch.float32)[None, None, :, :]
        return cos, sin

    RopeTables._build = _build


def _stats(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(array.max()),
        "mean": float(array.mean()),
        "std": float(array.std()),
    }


def _tone(n: int) -> np.ndarray:
    times = np.arange(n, dtype=np.float64) / 24000.0
    return (0.05 * np.sin(2.0 * np.pi * 180.0 * times)).astype(np.float32)


def run_cell(shape: str, context: int, threads: int, collect: bool) -> dict:
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    _install_rope()
    spec = {"b": CANDIDATE_B, "c": CANDIDATE_C}[shape]
    model = ExperimentalDialogue(spec)
    model.reset_deterministic()
    model.eval()
    model.set_max_context(context)
    tables = rope_tables()
    tables.temporal_index = -1
    cache = initial_cache(model, "stack", context)
    prev = torch.zeros(1, 8, dtype=torch.long)
    lang = torch.tensor([3], dtype=torch.long)
    user = torch.arange(8).view(1, 8)
    for index in range(context):
        result, cache, _ = step_variant(model, ((user + index) % 1024).contiguous(), prev, lang, cache, index, "stack")
        prev = result.codes.detach()
    codec = load_frozen_codec()
    encoder = StreamingEncoder(codec)
    decoder = StreamingDecoder(codec)
    encoder.push(_tone(2240))
    series = {name: [] for name in ("encode", "temporal", "depth", "dialogue", "decode", "complete")}
    codebooks = None
    if not collect:
        gc.disable()
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    try:
        for step in range(WARMUP + MEASURE):
            started = time.perf_counter()
            frames, _ = encoder.push(_tone(HOP))
            encode = (time.perf_counter() - started) * 1000.0
            if len(frames) != 1:
                raise RuntimeError(f"expected one hop, got {len(frames)}")
            started = time.perf_counter()
            result, cache, _ = step_variant(model, frames[0], prev, lang, cache, context + step, "stack")
            dialogue = (time.perf_counter() - started) * 1000.0
            prev = result.codes.detach()
            codebooks = int(result.codes.shape[-1])
            started = time.perf_counter()
            decoder.decode_frame(result.codes)
            decode = (time.perf_counter() - started) * 1000.0
            if step < WARMUP:
                continue
            series["encode"].append(encode)
            series["temporal"].append(result.temporal_seconds * 1000.0)
            series["depth"].append(result.depth_seconds * 1000.0)
            series["dialogue"].append(dialogue)
            series["decode"].append(decode)
            series["complete"].append(encode + dialogue + decode)
    finally:
        if not collect:
            gc.enable()
    elapsed = time.perf_counter() - wall_start
    complete = np.asarray(series["complete"], dtype=np.float64)
    cut = float(np.percentile(complete, 95))
    slow = complete >= cut
    spikes = {}
    for name, values in series.items():
        array = np.asarray(values, dtype=np.float64)
        spikes[name] = {
            "all_p50": float(np.percentile(array, 50)),
            "slow_frame_p50": float(np.percentile(array[slow], 50)),
        }
    summary = _stats(series["complete"])
    return {
        "status": "measured",
        "shape": shape,
        "context": context,
        "threads": int(torch.get_num_threads()),
        "gc_during_measure": collect,
        "warmup": WARMUP,
        "measured": MEASURE,
        "codebooks": codebooks,
        "machine": platform.machine(),
        "components": {name: _stats(values) for name, values in series.items()},
        "slow_frame_components": spikes,
        "real_time_factor": summary["mean"] / (1000.0 / 75.0),
        "p50_within_deadline": summary["p50"] <= 1000.0 / 75.0,
        "p99_within_deadline": summary["p99"] <= 1000.0 / 75.0,
        "rtf_at_or_below_0_70": summary["mean"] <= 0.70 * (1000.0 / 75.0),
        "cpu_percent_of_one_core": (time.process_time() - cpu_start) / elapsed * 100.0,
        "rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "optimizer_step": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--gc", choices=("on", "off"), default="on")
    args = parser.parse_args()
    try:
        report = run_cell(args.shape, args.context, args.threads, args.gc == "on")
    except Exception as exc:
        report = {
            "status": "failed",
            "shape": args.shape,
            "context": args.context,
            "threads": args.threads,
            "error": f"{type(exc).__name__}: {exc}",
            "optimizer_step": False,
        }
    print(json.dumps(report))


if __name__ == "__main__":
    main()
