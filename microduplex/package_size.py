"""Measure neural package size. This does not download or compress anything."""

from __future__ import annotations

from pathlib import Path


# Decimal megabytes. The project limit is strictly below 200 MB.
PACKAGE_LIMIT_BYTES = 200 * 1000 * 1000

NEURAL_SUFFIXES = {
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".onnx",
    ".gguf",
    ".tflite",
    ".mlmodel",
    ".ort",
    ".ckpt",
    ".npz",
    ".task",
}


def measure_tree(root: Path) -> dict:
    if not root.exists():
        raise FileNotFoundError(root)
    files = []
    neural_bytes = 0
    total_bytes = 0
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        size = path.stat().st_size
        total_bytes += size
        neural = path.suffix.lower() in NEURAL_SUFFIXES or path.name.endswith(".mlpackage")
        if neural:
            neural_bytes += size
        files.append({"path": str(path.relative_to(root)), "bytes": size, "neural_asset": neural})
    return {
        "root": str(root),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "neural_bytes": neural_bytes,
        "limit_bytes": PACKAGE_LIMIT_BYTES,
        "limit_definition": "200 MB = 200000000 bytes",
        "neural_package_under_limit": neural_bytes < PACKAGE_LIMIT_BYTES,
        "files": files,
        "measured": True,
    }
