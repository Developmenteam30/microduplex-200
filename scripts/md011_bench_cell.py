"""One MD-011 latency cell. Prints a JSON object. Does not train or write frozen files."""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import INIT_SEED, DialogueD1  # noqa: E402
from microduplex.live_pipeline import HOP, StreamingDecoder, StreamingEncoder, load_frozen_codec  # noqa: E402
from microduplex.md007_kernels import RopeTables, initial_cache, rope_tables, step_variant  # noqa: E402
from microduplex.md011_experimental import CANDIDATE_B, CANDIDATE_C, D1, ExperimentalDialogue  # noqa: E402

WARMUP = 12
MEASURE = 40


def _install_rope() -> None:
    def _build(self, frame_index: int):
        positions = torch.tensor([frame_index], dtype=torch.long, device=self.inv.device)
        angles = positions.to(dtype=torch.float32)[:, None] * self.inv[None, :]
        cos = angles.cos().to(dtype=torch.float32)[None, None, :, :]
        sin = angles.sin().to(dtype=torch.float32)[None, None, :, :]
        return cos, sin

    RopeTables._build = _build


def _move_tables(device: str) -> None:
    tables = rope_tables()
    tables.inv = tables.inv.to(device)
    tables.depth = tuple((cos.to(device), sin.to(device)) for cos, sin in tables.depth)
    tables.temporal_index = -1


def _slots(model, device: str, context: int):
    cache = initial_cache(model, "stack", context)
    if device != "cpu":
        for slot in cache:
            slot.k = slot.k.to(device)
            slot.v = slot.v.to(device)
            slot.k_spare = slot.k_spare.to(device)
            slot.v_spare = slot.v_spare.to(device)
    return cache


def _stats(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "mean": float(array.mean()),
    }


def _tone(n: int) -> np.ndarray:
    times = np.arange(n, dtype=np.float64) / 24000.0
    return (0.05 * np.sin(2.0 * np.pi * 180.0 * times)).astype(np.float32)


def _model(shape: str, precision: str):
    if shape == "d1" and precision == "fp32":
        model = DialogueD1()
        model.reset_deterministic(INIT_SEED)
        model.eval()
        return model, "dialogue_d1.DialogueD1"
    spec = {"d1": D1, "b": CANDIDATE_B, "c": CANDIDATE_C}[shape]
    model = ExperimentalDialogue(spec)
    model.reset_deterministic(INIT_SEED)
    model.eval()
    if precision == "fp16":
        model.half()
    elif precision == "int8":
        torch.backends.quantized.engine = "qnnpack"
        model = torch.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
        model.eval()
    elif precision != "fp32":
        raise ValueError(precision)
    return model, "experimental"


def run_cell(shape: str, device: str, context: int, precision: str) -> dict:
    if device == "mps" and not torch.backends.mps.is_available():
        return {"status": "unavailable", "shape": shape, "device": device, "context": context, "precision": precision}
    torch.set_num_threads(8)
    _install_rope()
    model, origin = _model(shape, precision)
    if device != "cpu":
        model.to(device)
    model.set_max_context(context)
    _move_tables(device)
    cache = _slots(model, device, context)
    prev = torch.zeros(1, 8, dtype=torch.long, device=device)
    lang = torch.tensor([3], dtype=torch.long, device=device)
    user = torch.arange(8, device=device).view(1, 8)
    for index in range(context):
        result, cache, _bucket = step_variant(model, ((user + index) % 1024).contiguous(), prev, lang, cache, index, "stack")
        prev = result.codes.detach().to(device)
    codec = load_frozen_codec()
    encoder = StreamingEncoder(codec)
    decoder = StreamingDecoder(codec)
    encoder.push(_tone(2240))
    encode_ms, temporal_ms, depth_ms, step_ms, decode_ms, complete_ms = [], [], [], [], [], []
    codebooks = None
    if device == "mps":
        torch.mps.synchronize()
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    for step in range(WARMUP + MEASURE):
        if device == "mps":
            torch.mps.synchronize()
        started = time.perf_counter()
        frames, _encode_s = encoder.push(_tone(HOP))
        encode = (time.perf_counter() - started) * 1000.0
        if len(frames) != 1:
            raise RuntimeError(f"expected one hop, got {len(frames)}")
        if device == "mps":
            torch.mps.synchronize()
        started = time.perf_counter()
        result, cache, _bucket = step_variant(
            model, frames[0].to(device), prev, lang, cache, context + step, "stack"
        )
        if device == "mps":
            torch.mps.synchronize()
        step_wall = (time.perf_counter() - started) * 1000.0
        codes = result.codes.detach().to("cpu")
        prev = result.codes.detach().to(device)
        codebooks = int(codes.shape[-1])
        if device == "mps":
            torch.mps.synchronize()
        started = time.perf_counter()
        decoder.decode_frame(codes)
        decode = (time.perf_counter() - started) * 1000.0
        if step < WARMUP:
            continue
        encode_ms.append(encode)
        temporal_ms.append(result.temporal_seconds * 1000.0)
        depth_ms.append(result.depth_seconds * 1000.0)
        step_ms.append(step_wall)
        decode_ms.append(decode)
        complete_ms.append(encode + step_wall + decode)
    elapsed = time.perf_counter() - wall_start
    cpu_ratio = (time.process_time() - cpu_start) / elapsed if elapsed else 0.0
    complete = _stats(complete_ms)
    return {
        "status": "measured",
        "shape": shape,
        "origin": origin,
        "device": device,
        "context": context,
        "precision": precision,
        "machine": platform.machine(),
        "threads": int(torch.get_num_threads()),
        "warmup": WARMUP,
        "measured": MEASURE,
        "codebooks": codebooks,
        "encode_ms": _stats(encode_ms),
        "temporal_ms": _stats(temporal_ms),
        "depth_ms": _stats(depth_ms),
        "dialogue_ms": _stats(step_ms),
        "decode_ms": _stats(decode_ms),
        "complete_ms": complete,
        "real_time_factor": complete["mean"] / (1000.0 / 75.0),
        "meets_13_333": complete["p50"] <= 1000.0 / 75.0,
        "meets_rtf_1": complete["mean"] <= 1000.0 / 75.0,
        "meets_rtf_0_70": complete["mean"] <= 0.70 * (1000.0 / 75.0),
        "cpu_percent_of_one_core": cpu_ratio * 100.0,
        "rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "optimizer_step": False,
        "source": "untrained_initializer",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--precision", default="fp32")
    args = parser.parse_args()
    try:
        report = run_cell(args.shape, args.device, args.context, args.precision)
    except Exception as exc:
        report = {
            "status": "failed",
            "shape": args.shape,
            "device": args.device,
            "context": args.context,
            "precision": args.precision,
            "error": f"{type(exc).__name__}: {exc}",
            "optimizer_step": False,
        }
    print(json.dumps(report))


if __name__ == "__main__":
    main()
