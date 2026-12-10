"""Load the frozen MD-029B.5 synthetic dataset for the existing Candidate C loss path.

The canonical source does not encode audio. The generated source is the existing
MD-028 generator and is selected only when the caller names it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from microduplex.live_pipeline import FROZEN_ENCODEC_SHA256
from microduplex.md028_experiment import (
    CODEBOOKS,
    CONTEXT_FRAMES,
    PATTERNS,
    VOCAB,
    dataset_fingerprint,
    generate_dataset,
    tensor_sha256,
    training_fields,
)

CANONICAL_FORMAT = "md029b5-synthetic-dataset-1"
CANONICAL_BYTES = 288546
CANONICAL_SHA256 = "f0ffe0e4ffd478fc0aa1b709e2e19f858430141fe0d508c3f4b516275977f216"
CANONICAL_FINGERPRINT = "9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af"
CANONICAL_DATASET = Path(__file__).resolve().parent.parent / "artifacts" / "md029b5" / "dataset.pt"
CANONICAL_MANIFEST = Path(__file__).resolve().parent.parent / "artifacts" / "md029b5" / "manifest.json"
STORED_FIELDS = ("user_tokens", "companion_tokens", "user_activity", "companion_activity", "turn")
TOKEN_FIELDS = ("user_tokens", "companion_tokens")
LABEL_FIELDS = ("user_activity", "companion_activity", "turn")


class CanonicalDatasetError(RuntimeError):
    def __init__(self, reason: str, detail: str):
        self.reason = reason
        super().__init__(f"{reason}: {detail}")


@dataclass(frozen=True)
class CanonicalContract:
    nbytes: int
    sha256: str
    fingerprint: str
    format: str
    encodec_sha256: str


FROZEN_CONTRACT = CanonicalContract(
    nbytes=CANONICAL_BYTES,
    sha256=CANONICAL_SHA256,
    fingerprint=CANONICAL_FINGERPRINT,
    format=CANONICAL_FORMAT,
    encodec_sha256=FROZEN_ENCODEC_SHA256,
)


def prepare_example(example: dict) -> dict:
    """Add the training fields build_example adds. Stored tensors are the same objects."""
    prepared = {
        "name": example["name"],
        "split": example["split"],
        "user_tokens": example["user_tokens"],
        "companion_tokens": example["companion_tokens"],
        "user_activity": example["user_activity"],
        "companion_activity": example["companion_activity"],
        "turn": example["turn"],
    }
    prepared.update(training_fields(example["companion_tokens"]))
    return prepared


def load_training_source(source: str, codec=None) -> dict:
    """Select canonical or generated data. There is no automatic fallback."""
    if source == "canonical":
        return load_canonical_dataset()
    if source == "generated":
        if codec is None:
            raise CanonicalDatasetError("codec_required", "generated source requires the existing codec")
        dataset = generate_dataset(codec)
        return {**dataset, "source": "generated"}
    raise CanonicalDatasetError("source", "source must be canonical or generated")


def load_canonical_dataset(
    path: Path | None = None,
    manifest_path: Path | None = None,
    contract: CanonicalContract = FROZEN_CONTRACT,
) -> dict:
    dataset_path = Path(path) if path is not None else CANONICAL_DATASET
    manifest_file = Path(manifest_path) if manifest_path is not None else CANONICAL_MANIFEST
    if not dataset_path.is_file() or not manifest_file.is_file():
        raise CanonicalDatasetError("missing", f"missing {dataset_path} or {manifest_file}")
    payload_bytes = dataset_path.read_bytes()
    digest = hashlib.sha256(payload_bytes).hexdigest()
    if len(payload_bytes) != contract.nbytes or digest != contract.sha256:
        raise CanonicalDatasetError("sha256", f"{dataset_path} is {len(payload_bytes)} bytes and sha256 {digest}")
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("dataset_sha256") != contract.sha256 or manifest.get("dataset_bytes") != contract.nbytes:
        raise CanonicalDatasetError("sha256", "manifest dataset hash does not match the contract")
    if manifest.get("encodec_sha256") != contract.encodec_sha256:
        raise CanonicalDatasetError("encodec", "manifest EnCodec hash does not match the frozen checkpoint")
    if manifest.get("format") != contract.format:
        raise CanonicalDatasetError("format", "manifest format does not match the contract")
    if manifest.get("fingerprint") != contract.fingerprint:
        raise CanonicalDatasetError("fingerprint", "manifest fingerprint does not match the contract")
    payload = torch.load(dataset_path, map_location="cpu", weights_only=True)
    if payload.get("format") != contract.format:
        raise CanonicalDatasetError("format", f"payload format is {payload.get('format')}")
    if payload.get("fingerprint") != contract.fingerprint:
        raise CanonicalDatasetError("fingerprint", "stored fingerprint does not match the contract")
    examples = payload.get("examples")
    if not isinstance(examples, list) or len(examples) != len(PATTERNS):
        raise CanonicalDatasetError("count", "canonical dataset does not contain 12 examples")
    names = [example.get("name") for example in examples]
    if names != [spec["name"] for spec in PATTERNS]:
        raise CanonicalDatasetError("order", "example names or order differ from PATTERNS")
    splits = [example.get("split") for example in examples]
    if splits != [spec["split"] for spec in PATTERNS]:
        raise CanonicalDatasetError("split", "example splits differ from PATTERNS")
    fingerprint = dataset_fingerprint(examples)
    if fingerprint != contract.fingerprint:
        raise CanonicalDatasetError("fingerprint", "recomputed fingerprint does not match the contract")
    _validate_tensors(examples)
    components = manifest.get("components")
    if not isinstance(components, list) or len(components) != len(examples):
        raise CanonicalDatasetError("component_hash", "manifest components do not cover the examples")
    for example, component in zip(examples, components):
        if component.get("name") != example["name"] or component.get("split") != example["split"]:
            raise CanonicalDatasetError("component_hash", f"manifest row does not match {example['name']}")
        hashes = component.get("hashes") or {}
        for key in STORED_FIELDS:
            if hashes.get(key) != tensor_sha256(example[key]):
                raise CanonicalDatasetError("component_hash", f"{example['name']} {key} hash differs")
    prepared = [prepare_example(example) for example in examples]
    train = [example for example in prepared if example["split"] == "train"]
    validation = [example for example in prepared if example["split"] == "validation"]
    if len(train) != 8 or len(validation) != 4:
        raise CanonicalDatasetError("split", "canonical split is not 8 train and 4 validation")
    if dataset_fingerprint(prepared) != fingerprint:
        raise CanonicalDatasetError("fingerprint", "preparing training fields changed the fingerprint")
    return {
        "source": "canonical",
        "format": payload["format"],
        "fingerprint": fingerprint,
        "sha256": digest,
        "examples": prepared,
        "train": train,
        "validation": validation,
        "example_count": len(prepared),
        "train_count": len(train),
        "validation_count": len(validation),
    }


def _validate_tensors(examples: list[dict]) -> None:
    for example in examples:
        for key in TOKEN_FIELDS:
            tensor = example.get(key)
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != (CONTEXT_FRAMES, CODEBOOKS):
                raise CanonicalDatasetError("shape", f"{example.get('name')} {key} shape is invalid")
            if tensor.dtype != torch.int64:
                raise CanonicalDatasetError("dtype", f"{example.get('name')} {key} dtype is {tensor.dtype}")
            if int(tensor.min()) < 0 or int(tensor.max()) >= VOCAB:
                raise CanonicalDatasetError("token_range", f"{example.get('name')} {key} is outside 0..{VOCAB - 1}")
        for key in LABEL_FIELDS:
            tensor = example.get(key)
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != (CONTEXT_FRAMES,):
                raise CanonicalDatasetError("shape", f"{example.get('name')} {key} shape is invalid")
            if tensor.dtype != torch.int64:
                raise CanonicalDatasetError("dtype", f"{example.get('name')} {key} dtype is {tensor.dtype}")
        activity = set(int(value) for value in torch.unique(example["user_activity"]).tolist())
        activity.update(int(value) for value in torch.unique(example["companion_activity"]).tolist())
        if not activity <= {0, 1}:
            raise CanonicalDatasetError("label_range", f"{example.get('name')} activity is outside 0..1")
        turns = set(int(value) for value in torch.unique(example["turn"]).tolist())
        if not turns <= {0, 1, 2, 3}:
            raise CanonicalDatasetError("label_range", f"{example.get('name')} turn is outside 0..3")
