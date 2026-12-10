"""Frozen-asset fingerprints for MD-023. This module only reads files."""

from __future__ import annotations

import hashlib
from pathlib import Path

from microduplex.candidate_c_config import configuration_hash
from microduplex.canonical_source import CanonicalSourceError, canonical_blob_sha256
from microduplex.md011_experimental import ENCODEC_BYTES, PACKAGE_LIMIT, package_bytes, weight_bytes

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"

YAML_RELATIVE = "configs/candidate_c_training.yaml"
EXPECTED = {
    "microduplex/dialogue_d1.py": "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa",
    "microduplex/encodec_stream.py": "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953",
    YAML_RELATIVE: "30a3db5cee680572b3752b0eea3e4486b6499d22f5d4bf10ec194c6b25b8f63b",
    "encodec_checkpoint": "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf",
    "configuration_sha256": "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def weight_fingerprint(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _source_hash(root: Path, relative: str) -> tuple[str | None, str | None]:
    """Canonical blob hash, or an explicit error. Never a raw working-tree hash."""
    try:
        return canonical_blob_sha256(root, relative), None
    except CanonicalSourceError as exc:
        return None, str(exc)


def frozen_report(source_root: Path | None = None) -> dict:
    root = Path(source_root) if source_root is not None else ROOT
    dialogue_hash, dialogue_error = _source_hash(root, "microduplex/dialogue_d1.py")
    adapter_hash, adapter_error = _source_hash(root, "microduplex/encodec_stream.py")
    yaml_hash, yaml_error = _source_hash(root, YAML_RELATIVE)
    checkpoint_hash = sha256_file(CHECKPOINT) if CHECKPOINT.exists() else None
    config_hash = configuration_hash()
    hashes = {
        "microduplex/dialogue_d1.py": dialogue_hash,
        "microduplex/encodec_stream.py": adapter_hash,
        YAML_RELATIVE: yaml_hash,
        "encodec_checkpoint": checkpoint_hash,
        "configuration_sha256": config_hash,
    }
    return {
        "hashes": hashes,
        "expected": EXPECTED,
        "dialogue_d1_unchanged": dialogue_hash == EXPECTED["microduplex/dialogue_d1.py"],
        "adapter_unchanged": adapter_hash == EXPECTED["microduplex/encodec_stream.py"],
        "yaml_unchanged": yaml_hash == EXPECTED[YAML_RELATIVE],
        "checkpoint_unchanged": checkpoint_hash == EXPECTED["encodec_checkpoint"],
        "configuration_unchanged": config_hash == EXPECTED["configuration_sha256"],
        "checkpoint_bytes": CHECKPOINT.stat().st_size if CHECKPOINT.exists() else None,
        "checkpoint_bytes_match_accounting_constant": CHECKPOINT.exists() and CHECKPOINT.stat().st_size == ENCODEC_BYTES,
        "source_errors": {
            "microduplex/dialogue_d1.py": dialogue_error,
            "microduplex/encodec_stream.py": adapter_error,
            YAML_RELATIVE: yaml_error,
        },
    }


def package_report(model) -> dict:
    dialogue = weight_bytes(model)
    report = package_bytes(dialogue)
    report["parameter_bytes"] = dialogue
    report["limit_bytes"] = PACKAGE_LIMIT
    report["checkpoint_file_bytes"] = CHECKPOINT.stat().st_size if CHECKPOINT.exists() else None
    report["within_limit"] = report["total_bytes"] < PACKAGE_LIMIT
    return report
