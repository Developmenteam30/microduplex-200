#!/usr/bin/env python3
"""MD-003 codec smoke run.

Trains for a few steps on synthetic noise when --smoke is set. That checks the
graph. It does not measure speech quality, and it cannot pass the listening gate.
Real speech training requires a consented manifest passed with --data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="MD-003 codec-only run")
    parser.add_argument("--variant", choices=("c1", "c2", "c3"), default="c1")
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--steps", type=int, default=0, help="Speech steps. Requires --data. Does not pass the listening gate.")
    parser.add_argument("--data", type=Path, help="Directory of consented 24 kHz wavs. Not downloaded by this script.")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.data is not None:
        from microduplex.project_gate import operation_allowed

        if not operation_allowed("md003b_training"):
            print("Refusing to train: participant training is not authorized.", file=sys.stderr)
            return 2
    if args.data is None and args.smoke_steps <= 0:
        print("Refusing to train: pass --data with a consented corpus or --smoke-steps for a graph check.", file=sys.stderr)
        return 2
    if args.data is not None and args.steps <= 0 and args.smoke_steps <= 0:
        print("Refusing to train: --data needs --steps. Listening tests are still required after training.", file=sys.stderr)
        return 2

    import torch

    from microduplex.codec.gates import evaluate_gates
    from microduplex.codec.model import HOP, build_codec, reconstruction_loss
    from microduplex.codec.size import variant_table

    variant = next(row for row in variant_table() if row["id"] == args.variant)
    torch.manual_seed(0)
    model = build_codec(variant)
    device = torch.device("cpu")
    model.to(device)
    if args.data is not None:
        waveform = _load_batch(args.data, device)
        step_count = args.steps
    else:
        waveform = torch.randn(1, 1, HOP * 2, device=device)
        step_count = args.smoke_steps
    start = time.perf_counter()
    reconstructed, vq_loss = model(waveform)
    forward_seconds = time.perf_counter() - start
    causal_ok = _encoder_is_causal(model, waveform)
    streaming_ok = _decoder_matches_stream(model, waveform)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    losses = []
    for _ in range(step_count):
        optimizer.zero_grad(set_to_none=True)
        prediction, penalty = model(waveform)
        loss = reconstruction_loss(prediction, waveform) + penalty
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    export_path = args.report.with_suffix(".int8.pt")
    export_bytes = _write_int8(model, export_path)
    report = {
        "experiment_id": "MD-003",
        "variant": args.variant,
        "sample_rate": 24000,
        "frame_rate": 12.5,
        "encoder_causal": causal_ok,
        "decoder_streaming": streaming_ok,
        "encoder_params": variant["encoder_params"],
        "decoder_params": variant["decoder_params"],
        "encoder_cap": variant["encoder_cap"],
        "decoder_cap": variant["decoder_cap"],
        "quantizer_params": variant["quantizer_params"],
        "languages_evaluated": [],
        "human_listening_passed": False,
        "content_preserved": None,
        "exported_checkpoint_bytes": export_bytes,
        "export_path": str(export_path),
        "network_used_at_inference": False,
        "training_loss_decreased": len(losses) >= 2 and losses[-1] < losses[0],
        "smoke_losses": losses,
        "forward_seconds_two_frames": forward_seconds,
        "reconstructed_samples": int(reconstructed.shape[-1]),
        "vq_loss": float(vq_loss.detach()),
        "speech_metrics": "not_measured",
        "mobile_metrics": "not_measured",
        "host": "local run, not a phone",
        "peak_rss_bytes": _peak_rss(),
        "audio_source": "consented_wavs" if args.data is not None else "synthetic_noise",
    }
    report["gates"] = evaluate_gates(report)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.report), "gates_passed": report["gates"]["passed"]}, indent=2))
    return 0


def _encoder_is_causal(model, waveform):
    import torch

    base = model.encode_frames(waveform)
    changed = waveform.clone()
    changed[..., -10:] += 5
    shifted = model.encode_frames(changed)
    return torch.equal(base[..., :-1], shifted[..., :-1])


def _decoder_matches_stream(model, waveform):
    import torch

    from microduplex.codec.model import stream_roundtrip

    streamed = stream_roundtrip(model, waveform)
    codes = model.encode_frames(waveform)
    offline = model.decode_frames(codes)
    length = min(streamed.shape[-1], offline.shape[-1])
    return torch.allclose(streamed[..., :length], offline[..., :length], atol=1e-4, rtol=1e-4)


def _load_batch(directory: Path, device):
    import wave

    import torch

    from microduplex.codec.model import HOP

    clips = []
    for path in sorted(directory.glob("*.wav")):
        with wave.open(str(path), "rb") as handle:
            if handle.getframerate() != 24000 or handle.getsampwidth() != 2:
                continue
            frames = handle.getnframes()
            channels = handle.getnchannels()
            raw = handle.readframes(frames)
            samples = torch.frombuffer(bytearray(raw), dtype=torch.int16).float().div(32768)
            samples = samples.view(-1, channels).t().contiguous()
            for channel in samples:
                usable = channel.numel() // HOP * HOP
                if usable >= HOP * 2:
                    clips.append(channel[: HOP * 2])
        if len(clips) >= 4:
            break
    if not clips:
        raise SystemExit("No 24 kHz 16-bit wavs with at least two frames were found.")
    return torch.stack(clips[:1], dim=0).unsqueeze(1).to(device)


def _peak_rss() -> int | None:
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes. Linux reports kilobytes.
    if usage > 10**12:
        return int(usage)
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def _write_int8(model, path: Path) -> int:
    import torch

    payload = {}
    for name, tensor in model.state_dict().items():
        if tensor.dtype.is_floating_point:
            scale = tensor.detach().abs().max().clamp(min=1e-8) / 127
            payload[name] = {
                "values": torch.clamp(torch.round(tensor.detach() / scale), -127, 127).to(torch.int8).cpu(),
                "scale": scale.cpu(),
            }
        else:
            payload[name] = tensor.cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path.stat().st_size


if __name__ == "__main__":
    raise SystemExit(main())
