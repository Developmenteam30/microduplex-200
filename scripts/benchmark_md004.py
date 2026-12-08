"""Benchmark published codecs on the accepted FLEURS validation split.

No training. The test split is not read. Existing checkpoints are only hashed.
"""

from __future__ import annotations

import csv
import json
import resource
import sys
import time
import wave
from array import array
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.c3_guard import file_sha256  # noqa: E402
from microduplex.codec.objectives import stable_spectral_convergence  # noqa: E402
from microduplex.codec_eval import scale_audit, stoi_pair, waveform_l1  # noqa: E402
from microduplex.fleurs_train import precheck  # noqa: E402
from microduplex.fsq_guard import C3_SHA256, C3D_SHA256, FSQ_D1_SHA256  # noqa: E402

SAMPLE_RATE = 24000
MIN_SAMPLES = 24000
MAX_SAMPLES = 48000
SEED = 20261202
FSQ_PATH = ROOT / "checkpoints" / "md003d1" / "fsq" / "best.pt"
C3_PATH = ROOT / "checkpoints" / "md003b3" / "c3" / "best.pt"
C3D_PATH = ROOT / "checkpoints" / "md003c2" / "c3d" / "best.pt"
D3_PATH = ROOT / "checkpoints" / "md003d3" / "fsq" / "best.pt"
TRAIN_MANIFEST_SHA256 = "dbcb3f271f021870c8622e99a0a4b0c4c6680f97012634fd05ab32618831dca2"
EVAL_MANIFEST_SHA256 = "6b1246bd3f69b972f637eda803bc7fba30fc55a768e034267afff59271e75486"
LISTENING = ROOT / "reports" / "md004" / "listening"


def main() -> int:
    before = _hashes()
    if _protection_issues(before):
        print(json.dumps({"refusing": _protection_issues(before)}))
        return 2
    checked = precheck(ROOT)
    if not checked["ok"]:
        print(json.dumps({"precheck_failed": checked["issues"]}))
        return 2
    manifest = ROOT / "reports" / "md004_listening_manifest.csv"
    manifest.write_text("sample_id,language,role,path,listener_score\n", encoding="utf-8")
    validation = [row for row in checked["rows"]["validation"] if row["language"] in ("hindi", "english")]
    clips = []
    for row in validation:
        audio = _read(row["path"])
        if audio.size < MIN_SAMPLES:
            continue
        clips.append({**row, "audio": audio[:MAX_SAMPLES]})
    print(f"validation clips {len(clips)}", flush=True)
    results = {
        "encodec_24khz_6kbps": _encodec(clips, 6.0),
        "encodec_24khz_24kbps": _encodec(clips, 24.0),
        "snac_24khz": _snac(clips),
        "mimi": _mimi(clips),
        "dac_24khz": _dac_blocked(),
    }
    if _hashes() != before:
        print(json.dumps({"refusing": "a protected file changed"}))
        return 2
    _write_outputs(results, before)
    print(json.dumps({"wrote": "md004", "hashes_unchanged": True}))
    return 0


def _encodec(clips: list[dict], bandwidth: float) -> dict:
    from encodec import EncodecModel

    print(f"encodec {bandwidth}", flush=True)
    started = time.perf_counter()
    model = EncodecModel.encodec_model_24khz()
    model.set_target_bandwidth(bandwidth)
    model.eval()
    hop = int(np.prod(model.encoder.ratios))
    identity = {
        "library": f"encodec {__import__('encodec').__version__ if hasattr(__import__('encodec'), '__version__') else '0.1.1'}",
        "checkpoint": "encodec_24khz-d7cc33bc.th",
        "bandwidth_kbps": bandwidth,
        "frame_rate_hz": model.frame_rate,
        "hop_samples": hop,
        "causal_flag": True,
        "segment": model.segment,
        "streaming_api": False,
    }
    metrics = _score_all(clips, lambda waveform: _run_encodec(model, waveform), f"encodec-{bandwidth:g}")
    streaming = _chunk_test(
        clips[0]["audio"],
        lambda waveform: _run_encodec(model, waveform),
        hop,
        "EnCodec 0.1.1 encode() has no cache argument. Each chunk is a separate forward. SLSTM discards its hidden state.",
    )
    checkpoint = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
    package = _package(model, f"encodec_{bandwidth:g}")
    package["official_checkpoint_bytes"] = checkpoint.stat().st_size if checkpoint.is_file() else None
    package["official_checkpoint_path"] = str(checkpoint) if checkpoint.is_file() else None
    _listening(model_name=f"encodec-{bandwidth:g}", clips=clips, reconstruct=lambda waveform: _run_encodec(model, waveform))
    del model
    identity["load_seconds"] = time.perf_counter() - started
    identity["peak_rss_bytes"] = _peak_rss()
    return {"runnable": True, "identity": identity, "metrics": metrics, "streaming": streaming, "package": package}


def _run_encodec(model, waveform: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(waveform).view(1, 1, -1)
    with torch.inference_mode():
        output = model(tensor)
    return output[0, 0, : waveform.shape[0]].numpy()


def _snac(clips: list[dict]) -> dict:
    from snac import SNAC

    print("snac", flush=True)
    model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()
    hop = int(np.prod(model.encoder_rates))
    identity = {
        "library": "snac",
        "checkpoint": "hubertsiuzdak/snac_24khz",
        "sampling_rate": model.sampling_rate,
        "hop_samples": hop,
        "vq_strides": list(model.vq_strides),
        "codebook_size": model.codebook_size,
        "noise": True,
        "attn_window_size": model.attn_window_size,
        "seed": SEED,
        "streaming_api": False,
    }

    def reconstruct(waveform: np.ndarray) -> np.ndarray:
        torch.manual_seed(SEED)
        tensor = torch.from_numpy(waveform).view(1, 1, -1)
        with torch.inference_mode():
            output, _codes = model(tensor)
        return output[0, 0, : waveform.shape[0]].numpy()

    metrics = _score_all(clips, reconstruct, "snac-24khz")
    streaming = _chunk_test(
        clips[0]["audio"],
        reconstruct,
        hop,
        "SNAC convolutions use symmetric padding. The 24 kHz config sets attn_window_size to null. Decode adds NoiseBlock noise, so the seed is fixed.",
    )
    from huggingface_hub import hf_hub_download

    weight = Path(hf_hub_download("hubertsiuzdak/snac_24khz", "pytorch_model.bin"))
    config = Path(hf_hub_download("hubertsiuzdak/snac_24khz", "config.json"))
    package = _package(model, "snac_24khz")
    package["official_checkpoint_bytes"] = weight.stat().st_size
    package["config_bytes"] = config.stat().st_size
    _listening(model_name="snac-24khz", clips=clips, reconstruct=reconstruct)
    del model
    identity["peak_rss_bytes"] = _peak_rss()
    return {"runnable": True, "identity": identity, "metrics": metrics, "streaming": streaming, "package": package}


def _mimi(clips: list[dict]) -> dict:
    from transformers import MimiModel

    print("mimi", flush=True)
    model = MimiModel.from_pretrained("kyutai/mimi").eval()
    quantizers = int(model.config.num_quantizers)
    used = 8
    hop = int(SAMPLE_RATE / model.config.frame_rate)
    identity = {
        "library": f"transformers {__import__('transformers').__version__}",
        "checkpoint": "kyutai/mimi",
        "config_num_quantizers": quantizers,
        "quantizers_used": used,
        "quantizer_choice": "8 codebooks is the published 1.1 kbps point: 8 x 11 bits x 12.5 Hz",
        "frame_rate_hz": model.config.frame_rate,
        "hop_samples": hop,
        "use_causal_conv": model.config.use_causal_conv,
        "conv_cache_argument": False,
        "streaming_api": "encoder_past_key_values covers the transformer cache only",
    }

    def reconstruct(waveform: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(waveform).view(1, 1, -1)
        with torch.inference_mode():
            output = model(tensor, num_quantizers=used)
        audio = output.audio_values[0, 0, : waveform.shape[0]]
        return audio.numpy()

    metrics = _score_all(clips, reconstruct, "mimi-8q")
    streaming = _chunk_test(
        clips[0]["audio"],
        reconstruct,
        hop,
        "transformers 4.46 MimiConv1d.forward left-pads each call from zeros and accepts no padding cache. encoder_past_key_values is not a convolution state.",
    )
    from huggingface_hub import hf_hub_download

    weight = Path(hf_hub_download("kyutai/mimi", "model.safetensors"))
    config = Path(hf_hub_download("kyutai/mimi", "config.json"))
    package = _package(model, "mimi")
    package["official_checkpoint_bytes"] = weight.stat().st_size
    package["config_bytes"] = config.stat().st_size
    _listening(model_name="mimi-8q", clips=clips, reconstruct=reconstruct)
    del model
    identity["peak_rss_bytes"] = _peak_rss()
    return {"runnable": True, "identity": identity, "metrics": metrics, "streaming": streaming, "package": package}


def _dac_blocked() -> dict:
    return {
        "runnable": False,
        "reconstruction_measured": False,
        "streaming_measured": False,
        "blocker": "uv pip install descript-audio-codec==1.0.0 failed while building llvmlite==0.50.0. descript-audiotools 0.7.2 depends on librosa 0.11.0, which depends on numba 0.68.1. The build called cmake and raised FileNotFoundError because cmake is not installed. The official DAC class was not replaced.",
        "checkpoint_bytes_from_github_release_0.0.4": 299001381,
        "checkpoint_url": "https://github.com/descriptinc/descript-audio-codec/releases/download/0.0.4/weights_24khz.pth",
    }


def _score_all(clips: list[dict], reconstruct, name: str) -> dict:
    totals = {language: [] for language in ("hindi", "english")}
    for index, clip in enumerate(clips, start=1):
        reference = clip["audio"]
        started = time.perf_counter()
        reconstruction = np.asarray(reconstruct(reference), dtype=np.float32)
        elapsed = time.perf_counter() - started
        totals[clip["language"]].append(_metrics(reference, reconstruction, elapsed))
        if index % 40 == 0:
            print(f"{name} {index}", flush=True)
    return {
        language: _average(items) | {"clips": len(items), "length_mismatches": sum(not item["length_match"] for item in items)}
        for language, items in totals.items()
    }


def _metrics(reference: np.ndarray, reconstruction: np.ndarray, elapsed: float) -> dict:
    output_samples = int(reconstruction.shape[0])
    aligned = reconstruction[: reference.shape[0]]
    if aligned.shape[0] < reference.shape[0]:
        length_match = False
        pair_reference = reference[: aligned.shape[0]]
    else:
        length_match = aligned.shape[0] == reference.shape[0]
        pair_reference = reference
    audit = scale_audit(pair_reference, aligned)
    intelligibility = stoi_pair(pair_reference, aligned, SAMPLE_RATE)
    window = torch.hann_window(1024)
    true_spec = torch.stft(torch.from_numpy(np.ascontiguousarray(pair_reference)), 1024, 256, window=window, return_complex=True).abs()
    pred_spec = torch.stft(torch.from_numpy(np.ascontiguousarray(aligned)), 1024, 256, window=window, return_complex=True).abs()
    convergence, _silent, _active = stable_spectral_convergence(true_spec, pred_spec)
    reference_rms = _rms(pair_reference)
    reconstruction_rms = _rms(aligned)
    return {
        "snr_db": audit["reported_snr_db"],
        "stoi": intelligibility["stoi"] if intelligibility["status"] == "valid" else None,
        "estoi": intelligibility["estoi"] if intelligibility["status"] == "valid" else None,
        "stoi_status": intelligibility["status"],
        "correlation": _correlation(pair_reference, aligned),
        "waveform_l1": waveform_l1(pair_reference, aligned),
        "spectral_convergence": float(convergence),
        "rms_ratio": reconstruction_rms / reference_rms if reference_rms else None,
        "peak_amplitude": float(np.max(np.abs(aligned))) if aligned.size else None,
        "reference_seconds": pair_reference.shape[0] / SAMPLE_RATE,
        "reconstruction_seconds": output_samples / SAMPLE_RATE,
        "length_match": length_match,
        "real_time_factor": elapsed / (pair_reference.shape[0] / SAMPLE_RATE) if pair_reference.size else None,
    }


def _chunk_test(audio: np.ndarray, reconstruct, hop: int, note: str) -> dict:
    usable = audio.shape[0] - (audio.shape[0] % hop)
    reference = audio[:usable]
    offline_started = time.perf_counter()
    offline = np.asarray(reconstruct(reference), dtype=np.float32)[:usable]
    offline_seconds = time.perf_counter() - offline_started
    first_started = time.perf_counter()
    first = np.asarray(reconstruct(reference[:hop]), dtype=np.float32)[:hop]
    first_seconds = time.perf_counter() - first_started
    pieces = [_fit(first, hop)]
    for start in range(hop, usable, hop):
        chunk = reference[start : start + hop]
        pieces.append(_fit(reconstruct(chunk), hop))
    streamed = np.concatenate(pieces)[:usable]
    offline = _fit(offline, usable)
    return {
        "note": note,
        "state_carried": False,
        "hop_samples": hop,
        "samples": usable,
        "offline_seconds": offline_seconds,
        "first_chunk_seconds": first_seconds,
        "first_chunk_audio_seconds": hop / SAMPLE_RATE,
        "offline_real_time_factor": offline_seconds / (usable / SAMPLE_RATE),
        "offline_vs_independent_chunks_max_abs": float(np.max(np.abs(offline - streamed))),
        "streaming_matches_offline": False,
        "peak_rss_bytes": _peak_rss(),
    }


def _package(model, name: str) -> dict:
    parameters = sum(parameter.numel() for parameter in model.parameters())
    path = ROOT / "reports" / "md004" / "int8" / f"{name}.int8.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for parameter_name, tensor in model.state_dict().items():
        if not tensor.dtype.is_floating_point:
            continue
        scale = tensor.detach().abs().max().clamp(min=1e-8) / 127
        payload[parameter_name] = {
            "values": torch.clamp(torch.round(tensor.detach() / scale), -127, 127).to(torch.int8).cpu(),
            "scale": scale.cpu(),
        }
    torch.save(payload, path)
    return {
        "parameters": parameters,
        "naive_int8_bytes": path.stat().st_size,
        "naive_int8_quality_measured": False,
        "naive_int8_note": "Per-tensor int8 storage of the loaded floating weights. Reconstruction was not repeated with these integers.",
    }


def _listening(model_name: str, clips: list[dict], reconstruct) -> None:
    LISTENING.mkdir(parents=True, exist_ok=True)
    manifest_path = ROOT / "reports" / "md004_listening_manifest.csv"
    rows = []
    for language in ("hindi", "english"):
        pool = [clip for clip in clips if clip["language"] == language]
        chosen = [pool[0], pool[len(pool) // 2]]
        for index, clip in enumerate(chosen):
            audio = clip["audio"]
            reconstruction = np.asarray(reconstruct(audio), dtype=np.float32)
            sample_id = f"{model_name}-{language}-{index:02d}"
            source = LISTENING / f"{sample_id}-source.wav"
            restored = LISTENING / f"{sample_id}-reconstruction.wav"
            _write_wav(source, audio[: reconstruction.shape[0]])
            _write_wav(restored, reconstruction[: audio.shape[0]])
            rows.append({"sample_id": sample_id, "language": language, "role": "source", "path": str(source.relative_to(ROOT)), "listener_score": ""})
            rows.append({"sample_id": sample_id, "language": language, "role": "reconstruction", "path": str(restored.relative_to(ROOT)), "listener_score": ""})
    with manifest_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sample_id", "language", "role", "path", "listener_score"])
        writer.writerows(rows)


def _write_outputs(results: dict, hashes: dict) -> None:
    comparison = {}
    metrics = {}
    streaming = {}
    package = {}
    for name, result in results.items():
        comparison[name] = {"runnable": result["runnable"], **{key: value for key, value in result.items() if key in {"identity", "blocker"}}}
        metrics[name] = result.get("metrics")
        streaming[name] = result.get("streaming")
        package[name] = result.get("package") or {
            "checkpoint_bytes_from_github_release_0.0.4": result.get("checkpoint_bytes_from_github_release_0.0.4"),
            "checkpoint_url": result.get("checkpoint_url"),
        }
    common = {"test_split_used": False, "training_performed": False, "hashes_unchanged": True, "hashes": hashes, "window_samples": MAX_SAMPLES, "minimum_samples": MIN_SAMPLES, "sample_rate": SAMPLE_RATE}
    _write(ROOT / "reports" / "md004_reconstruction_metrics.json", {**common, "candidates": metrics})
    _write(ROOT / "reports" / "md004_streaming.json", {**common, "candidates": streaming})
    _write(ROOT / "reports" / "md004_package.json", {**common, "candidates": package, "neural_package_limit_bytes": 200_000_000})
    _write(ROOT / "reports" / "md004_codec_comparison.json", {**common, "candidates": comparison})


def _fit(values, length: int) -> np.ndarray:
    array_values = np.asarray(values, dtype=np.float32).reshape(-1)
    if array_values.shape[0] >= length:
        return array_values[:length]
    return np.pad(array_values, (0, length - array_values.shape[0]))


def _average(items: list[dict]) -> dict:
    result = {}
    for key in items[0]:
        if isinstance(items[0][key], bool) or isinstance(items[0][key], str):
            continue
        values = [item[key] for item in items if item[key] is not None]
        result[key] = sum(values) / len(values) if values else None
    result["stoi_clips"] = sum(item["stoi"] is not None for item in items)
    return result


def _correlation(reference, reconstruction) -> float:
    left = np.asarray(reference, dtype=np.float64)
    right = np.asarray(reconstruction, dtype=np.float64)
    left = left - left.mean()
    right = right - right.mean()
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0:
        return 0.0
    return float(np.dot(left, right) / denominator)


def _rms(values) -> float:
    array_values = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(array_values * array_values))) if array_values.size else 0.0


def _read(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as handle:
        if handle.getframerate() != SAMPLE_RATE or handle.getnchannels() != 1 or handle.getsampwidth() != 2:
            raise RuntimeError(f"unexpected wav format: {path}")
        raw = handle.readframes(handle.getnframes())
    return np.ascontiguousarray(np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)


def _write_wav(path: Path, samples) -> None:
    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    pcm = array("h", (int(max(-32768, min(32767, round(float(value) * 32767)))) for value in values))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())


def _hashes() -> dict:
    hashes = {
        "fsq": file_sha256(FSQ_PATH),
        "c3": file_sha256(C3_PATH),
        "c3d": file_sha256(C3D_PATH),
        "train_manifest": file_sha256(ROOT / "datasets" / "external" / "fleurs" / "manifest.jsonl"),
        "eval_manifest": file_sha256(ROOT / "datasets" / "external" / "fleurs" / "eval_manifest.jsonl"),
    }
    if D3_PATH.is_file():
        hashes["fsq_d3"] = file_sha256(D3_PATH)
    return hashes


def _protection_issues(hashes: dict) -> list[str]:
    issues = []
    if hashes["fsq"] != FSQ_D1_SHA256:
        issues.append("fsq_checkpoint_hash_mismatch")
    if hashes["c3"] != C3_SHA256:
        issues.append("c3_checkpoint_hash_mismatch")
    if hashes["c3d"] != C3D_SHA256:
        issues.append("c3d_checkpoint_hash_mismatch")
    if hashes["train_manifest"] != TRAIN_MANIFEST_SHA256 or hashes["eval_manifest"] != EVAL_MANIFEST_SHA256:
        issues.append("manifest_hash_mismatch")
    return issues


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _peak_rss() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


if __name__ == "__main__":
    raise SystemExit(main())
