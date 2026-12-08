"""Extract FLEURS train rows and write 24 kHz copies.

The parquet files are left unchanged. A 24 kHz file is a new copy.
"""

from __future__ import annotations

import json
import sys
import wave
from array import array
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.external_audio import (  # noqa: E402
    conversion_method,
    convert_pcm16_rate,
    sha256_file,
)
from microduplex.speech_qc import (  # noqa: E402
    MAX_DURATION_SECONDS,
    MIN_DURATION_SECONDS,
    analyze_wav,
)


PROVENANCE = {
    "dataset_id": "google/fleurs",
    "licence_name": "CC-BY-4.0",
    "revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
    "source_url": "https://huggingface.co/datasets/google/fleurs",
    "licence_evidence_url": "https://huggingface.co/datasets/google/fleurs/raw/main/README.md",
    "upstream_recorded": True,
    "split": "train",
}


def _chunks(payload: bytes) -> dict[bytes, bytes]:
    offset = 12
    found = {}
    while offset + 8 <= len(payload):
        name = payload[offset:offset + 4]
        size = int.from_bytes(payload[offset + 4:offset + 8], "little")
        found[name] = payload[offset + 8:offset + 8 + size]
        offset += 8 + size + (size % 2)
    return found


def _mono_pcm16(payload: bytes) -> tuple[bytes, int]:
    if not payload.startswith(b"RIFF"):
        raise ValueError("not a wav")
    chunks = _chunks(payload)
    fmt = chunks[b"fmt "]
    data = chunks[b"data"]
    tag = int.from_bytes(fmt[0:2], "little")
    channels = int.from_bytes(fmt[2:4], "little")
    rate = int.from_bytes(fmt[4:8], "little")
    bits = int.from_bytes(fmt[14:16], "little")
    if tag == 1 and bits == 16:
        frames = data
        width = 2
    elif tag == 3 and bits == 32:
        floats = array("f")
        floats.frombytes(data[:len(data) - (len(data) % 4)])
        if sys.byteorder != "little":
            floats.byteswap()
        frames = array("h", [
            max(-32768, min(32767, int(round(max(-1.0, min(1.0, value)) * 32767.0))))
            for value in floats
        ])
        width = 2
        frames = frames.tobytes()
    else:
        raise ValueError(f"unsupported wav format {tag} bits {bits}")
    if channels == 1:
        return frames, rate
    if channels != 2:
        raise ValueError("source wav has more than two channels")
    import audioop
    return audioop.tomono(frames, width, 0.5, 0.5), rate


def _write_pcm16(path: Path, payload: bytes, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(payload)


def _audio_bytes(value) -> tuple[bytes | None, str | None]:
    if value is None:
        return None, None
    if isinstance(value, dict):
        payload = value.get("bytes")
        path = value.get("path")
        if isinstance(payload, (bytes, bytearray)):
            return bytes(payload), path
    if isinstance(value, (bytes, bytearray)):
        return bytes(value), None
    return None, None


def _audio_checks(report) -> list[str]:
    failures = []
    if report.sample_rate != 24000 or report.channels != 1 or report.sample_width_bytes != 2:
        failures.append("integrity")
    if report.clipped:
        failures.append("clipping")
    if report.silent:
        failures.append("silence")
    if report.duration_seconds < MIN_DURATION_SECONDS or report.duration_seconds > MAX_DURATION_SECONDS:
        failures.append("invalid_duration")
    if report.noisy:
        failures.append("noise")
    return failures


def process_file(parquet_path: Path, language: str, config: str, split: str = "train") -> dict:
    if split not in {"train", "validation", "test"}:
        raise ValueError(f"unsupported split {split}")
    container_sha = sha256_file(parquet_path)
    if split == "train":
        original_dir = parquet_path.parent / "original"
        processed_dir = ROOT / "datasets" / "processed" / "fleurs" / config
    else:
        original_dir = parquet_path.parent / split / "original"
        processed_dir = ROOT / "datasets" / "processed" / "fleurs" / config / split
    original_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    parquet = pq.ParquetFile(parquet_path)
    rows = []
    passed = 0
    failed = 0
    duration = 0.0
    index = 0
    for batch in parquet.iter_batches(batch_size=50):
        for offset in range(batch.num_rows):
            row = {name: batch.column(name)[offset].as_py() for name in batch.column_names}
            audio_bytes, source_name = _audio_bytes(row.get("audio"))
            if audio_bytes is None or not audio_bytes.startswith(b"RIFF"):
                failed += 1
                rows.append({
                    "dataset": "google/fleurs",
                    "config": config,
                    "language": language,
                    "row_index": index,
                    "status": "unsupported_audio_payload",
                })
                index += 1
                continue
            original_name = Path(source_name).name if source_name else f"row-{index}.wav"
            original_path = original_dir / f"{index:05d}-{original_name}"
            if not original_path.exists():
                original_path.write_bytes(audio_bytes)
            try:
                mono, source_rate = _mono_pcm16(audio_bytes)
            except (ValueError, KeyError) as exc:
                failed += 1
                rows.append({
                    "dataset": "google/fleurs",
                    "config": config,
                    "language": language,
                    "row_index": index,
                    "source_filename": original_name,
                    "status": f"unsupported_audio_payload:{exc}",
                })
                index += 1
                continue
            converted_path = processed_dir / f"{index:05d}.wav"
            _write_pcm16(converted_path, convert_pcm16_rate(mono, source_rate, 24000), 24000)
            report = analyze_wav(converted_path)
            check_failures = _audio_checks(report)
            usable = not check_failures
            if usable:
                passed += 1
                duration += report.duration_seconds
            else:
                failed += 1
            rows.append({
                "dataset": "google/fleurs",
                "revision": PROVENANCE["revision"],
                "source_url": PROVENANCE["source_url"],
                "licence": "CC-BY-4.0",
                "attribution": "Conneau et al., FLEURS, arXiv:2205.12446. Hugging Face google/fleurs.",
                "config": config,
                "language": language,
                "original_split": split,
                "local_split": split,
                "speaker_pseudonym": None,
                "speaker_metadata": "no speaker id in the published fields; gender class was not used as an identity",
                "gender_class": row.get("gender"),
                "source_filename": original_name,
                "source_container": parquet_path.name,
                "source_container_sha256": container_sha,
                "original_sha256": sha256_file(original_path),
                "converted_sha256": sha256_file(converted_path),
                "original_sample_rate": source_rate,
                "processed_sample_rate": 24000,
                "duration_seconds": report.duration_seconds,
                "checks": check_failures,
                "usable": usable,
                "processing": f"{conversion_method()} linear rate change to 24000 Hz, mono, 16-bit PCM. The rate change does not improve the source.",
            })
            index += 1
            if index % 250 == 0:
                print(f"{config} {index}", flush=True)
    return {
        "config": config,
        "rows": parquet.metadata.num_rows,
        "passed": passed,
        "failed": failed,
        "usable_seconds": round(duration, 3),
        "container_sha256": container_sha,
        "manifest_rows": rows,
    }


def main() -> int:
    from microduplex.external_audio import provenance_allows_download
    issues = provenance_allows_download(PROVENANCE)
    if issues:
        print(json.dumps({"download_blocked": issues}))
        return 2
    jobs = [
        (ROOT / "datasets/external/fleurs/hi_in/train-00000-of-00001.parquet", "hindi", "hi_in"),
        (ROOT / "datasets/external/fleurs/en_us/train-00000-of-00001.parquet", "english", "en_us"),
    ]
    summaries = []
    manifest = []
    for path, language, config in jobs:
        if not path.exists():
            print(f"missing {path}")
            return 2
        summary = process_file(path, language, config)
        manifest.extend(summary.pop("manifest_rows"))
        summaries.append(summary)
    manifest_path = ROOT / "datasets/external/fleurs/manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in manifest:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "milestone": "MD-003B1",
        "training_started": False,
        "librispeech_downloaded": False,
        "configs": summaries,
        "manifest": str(manifest_path.relative_to(ROOT)),
        "manifest_rows": len(manifest),
    }
    report_path = ROOT / "reports/md003b1_download_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
