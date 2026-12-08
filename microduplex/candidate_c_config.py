"""Immutable Candidate C training configuration. The shape is the MD-012 selection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from microduplex.dialogue_d1 import CODEBOOKS, INIT_SEED, MAX_CONTEXT, VOCAB
from microduplex.md011_experimental import CANDIDATE_C

ARCHITECTURE_VERSION = "md012-selected-1"
MODEL_ID = "c_compact"

# Class indices already fixed in MD-010. This file records them. It does not add classes.
LANGUAGE_IDS = {"hindi": 0, "english": 1, "hinglish": 2, "unspecified": 3}
TURN_IDS = {"silence": 0, "backchannel": 1, "hold": 2, "take_floor": 3}

CANONICAL = {
    "model_id": MODEL_ID,
    "architecture_version": ARCHITECTURE_VERSION,
    "replaces_d1": False,
    "temporal": {
        "layers": CANDIDATE_C.temporal_layers,
        "hidden": CANDIDATE_C.temporal_width,
        "heads": CANDIDATE_C.temporal_heads,
        "kv_heads": CANDIDATE_C.temporal_kv,
        "head_dim": CANDIDATE_C.temporal_width // CANDIDATE_C.temporal_heads,
        "feedforward": CANDIDATE_C.temporal_ff,
    },
    "depth": {
        "layers": CANDIDATE_C.depth_layers,
        "hidden": CANDIDATE_C.depth_width,
        "heads": CANDIDATE_C.depth_heads,
        "kv_heads": CANDIDATE_C.depth_kv,
        "head_dim": CANDIDATE_C.depth_width // CANDIDATE_C.depth_heads,
        "feedforward": CANDIDATE_C.depth_ff,
        "codebook_steps": CODEBOOKS,
        "parallel_codebooks": False,
    },
    "context_limit": MAX_CONTEXT,
    "codebooks": CODEBOOKS,
    "codebook_vocab": VOCAB,
    "sample_rate": 24000,
    "frame_rate_hz": 75,
    "frame_samples": 320,
    "codec_id": "encodec_24khz_6kbps",
    "parameter_count": 3_982_720,
    "initialization_seed": INIT_SEED,
    "language_ids": LANGUAGE_IDS,
    "turn_ids": TURN_IDS,
    "activity_logits": 2,
    "pytorch_threads": 4,
}


def configuration_hash(payload: dict | None = None) -> str:
    body = dict(payload or CANONICAL)
    body.pop("configuration_sha256", None)
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _scalar(token: str):
    if token == "true":
        return True
    if token == "false":
        return False
    if token[:1] in "-+" or token[:1].isdigit():
        return int(token)
    if len(token) >= 2 and token[0] == token[-1] and token[0] in {'"', "'"}:
        return token[1:-1]
    return token


def parse_yaml(text: str) -> dict:
    """Two-level mappings of scalars. Enough for configs/candidate_c_training.yaml."""
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, _, rest = stripped.partition(":")
        rest = rest.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if rest == "":
            child: dict = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _scalar(rest)
    return root


def _emit(value, indent: int) -> list[str]:
    pad = " " * indent
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            if isinstance(item, dict):
                lines.append(f"{pad}{key}:")
                lines.extend(_emit(item, indent + 2))
            elif isinstance(item, bool):
                lines.append(f"{pad}{key}: {'true' if item else 'false'}")
            else:
                lines.append(f"{pad}{key}: {item}")
        return lines
    raise TypeError(type(value))


def render_yaml() -> str:
    payload = dict(CANONICAL)
    payload["configuration_sha256"] = configuration_hash()
    header = (
        "# Candidate C training configuration. MD-012 selected this shape.\n"
        "# Loading this file does not authorize training and does not replace d1.\n"
    )
    return header + "\n".join(_emit(payload, 0)) + "\n"


def load_config(path: Path) -> dict:
    loaded = parse_yaml(Path(path).read_text(encoding="utf-8"))
    expected = configuration_hash({key: value for key, value in loaded.items() if key != "configuration_sha256"})
    if loaded.get("configuration_sha256") != expected:
        raise RuntimeError("candidate C configuration hash does not match the file body")
    if loaded.get("configuration_sha256") != configuration_hash():
        raise RuntimeError("candidate C configuration does not match the MD-012 shape")
    return loaded


def matches_implementation(loaded: dict, parameter_count: int) -> bool:
    temporal = loaded["temporal"]
    depth = loaded["depth"]
    return (
        loaded["model_id"] == CANDIDATE_C.name
        and temporal["layers"] == CANDIDATE_C.temporal_layers
        and temporal["hidden"] == CANDIDATE_C.temporal_width
        and temporal["heads"] == CANDIDATE_C.temporal_heads
        and temporal["kv_heads"] == CANDIDATE_C.temporal_kv
        and temporal["feedforward"] == CANDIDATE_C.temporal_ff
        and depth["layers"] == CANDIDATE_C.depth_layers
        and depth["hidden"] == CANDIDATE_C.depth_width
        and depth["heads"] == CANDIDATE_C.depth_heads
        and depth["kv_heads"] == CANDIDATE_C.depth_kv
        and depth["feedforward"] == CANDIDATE_C.depth_ff
        and depth["parallel_codebooks"] is False
        and loaded["codebooks"] == CODEBOOKS
        and loaded["codebook_vocab"] == VOCAB
        and loaded["context_limit"] == MAX_CONTEXT
        and loaded["parameter_count"] == parameter_count
        and loaded["replaces_d1"] is False
    )
