"""FLEURS train-split checks for the codec run.

The participant-consent hold is not read or changed here.
Test rows are never returned as training data.
"""

from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path


PINNED_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
POLICY = {
    "seed": 20261202,
    "steps": 500,
    "frames_per_step": 4,
    "batch_size": 1,
    "optimizer": "adam",
    "learning_rate": 1e-4,
    "betas": (0.9, 0.999),
    "selection_clips_per_language": 8,
    "validation_every_steps": 100,
    "loss": "l1_waveform + log_magnitude_l1 + vq",
}
LICENCE_FILES = (
    "datasets/external/fleurs/LICENCE_RECORD.txt",
    "docs/MD003B1_ATTRIBUTION.md",
    "docs/MD003B2_LICENSE_PROVENANCE.md",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _index_originals(directory: Path) -> dict[str, int]:
    found = {}
    if not directory.is_dir():
        return found
    for path in directory.glob("*.wav"):
        index_text, name = path.name.split("-", 1)
        found[name] = int(index_text)
    return found


def _processed_path(root: Path, config: str, split: str, index: int) -> Path:
    base = root / "datasets" / "processed" / "fleurs" / config
    if split == "train":
        return base / f"{index:05d}.wav"
    return base / split / f"{index:05d}.wav"


def _wav_ok(path: Path) -> bool:
    with wave.open(str(path), "rb") as handle:
        return handle.getframerate() == 24000 and handle.getnchannels() == 1 and handle.getsampwidth() == 2


def collect_split(root: Path, split: str) -> tuple[list[dict], list[str]]:
    if split == "train":
        manifest = root / "datasets" / "external" / "fleurs" / "manifest.jsonl"
    else:
        manifest = root / "datasets" / "external" / "fleurs" / "eval_manifest.jsonl"
    rows = []
    issues = []
    if not manifest.is_file():
        return [], [f"missing_manifest:{split}"]
    indexes = {
        "hi_in": _index_originals(_original_dir(root, "hi_in", split)),
        "en_us": _index_originals(_original_dir(root, "en_us", split)),
    }
    for row in _load_jsonl(manifest):
        if row.get("original_split") != split or row.get("local_split") != split:
            continue
        if row.get("usable") is not True:
            continue
        if row.get("revision") != PINNED_REVISION:
            issues.append("revision_mismatch")
            continue
        config = row.get("config")
        language = row.get("language")
        if config not in indexes or language not in {"hindi", "english"}:
            issues.append("unexpected_row")
            continue
        index = indexes[config].get(row.get("source_filename"))
        if index is None:
            issues.append(f"missing_original_index:{config}:{row.get('source_filename')}")
            continue
        path = _processed_path(root, config, split, index)
        if split != "train" and "validation" not in path.parts and "test" not in path.parts:
            issues.append("eval_path_not_separated")
        if split == "train" and ("validation" in path.parts or "test" in path.parts):
            issues.append("train_path_references_eval")
        if not path.is_file():
            issues.append(f"missing_file:{path}")
            continue
        if sha256_file(path) != row.get("converted_sha256"):
            issues.append(f"checksum_mismatch:{path.name}")
            continue
        if not _wav_ok(path):
            issues.append(f"bad_wav:{path.name}")
            continue
        rows.append({
            "language": language,
            "config": config,
            "split": split,
            "path": path,
            "converted_sha256": row["converted_sha256"],
        })
    return rows, issues


def _original_dir(root: Path, config: str, split: str) -> Path:
    base = root / "datasets" / "external" / "fleurs" / config
    if split == "train":
        return base / "original"
    return base / split / "original"


def precheck(root: Path) -> dict:
    issues: list[str] = []
    for relative in LICENCE_FILES:
        if not (root / relative).is_file():
            issues.append(f"missing_licence_record:{relative}")
    collected = {}
    for split in ("train", "validation", "test"):
        rows, split_issues = collect_split(root, split)
        issues.extend(split_issues)
        collected[split] = rows
    languages = {row["language"] for row in collected["train"]}
    if "hindi" not in languages or "english" not in languages:
        issues.append("language_missing")
    if not collected["validation"] or not collected["test"]:
        issues.append("eval_split_empty")
    return {
        "ok": not issues,
        "issues": sorted(set(issues)),
        "counts": {split: len(rows) for split, rows in collected.items()},
        "rows": collected,
        "policy": POLICY,
        "revision": PINNED_REVISION,
    }
