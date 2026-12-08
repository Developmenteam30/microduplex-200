"""Local environment inspection without installing packages or loading models."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


LLAMA_BINARIES = ("llama-cli", "llama-server", "llama-completion", "main")


def inspect_environment() -> dict:
    """Collect a factual snapshot. Missing optional tools stay missing."""
    report = {
        "inspected_at": datetime.now(timezone.utc).isoformat(),
        "operating_system": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "platform": platform.platform(),
            "mac_os": _macos_version(),
        },
        "cpu_architecture": _cpu_architecture(),
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": _python_executable(),
            "reported_machine": platform.machine(),
            "executable_format": _file_format(_python_executable()),
        },
        "memory": _memory(),
        "disk": _disk(),
        "pytorch": _optional_module("torch"),
        "mlx": _optional_module("mlx"),
        "cuda": _cuda_status(),
        "mps": _mps_status(),
        "llama_cpp": _llama_cpp(),
        "huggingface_cache": _huggingface_cache(),
        "notes": [
            "Optional packages were not installed.",
            "Existing caches and binaries were not modified.",
            "CUDA is not the accelerator on this Mac.",
        ],
    }
    return report


def _python_executable() -> str:
    return os.environ.get("PYTHON", "") or __import__("sys").executable


def _macos_version() -> dict | None:
    if platform.system() != "Darwin":
        return None
    sw_vers = shutil.which("sw_vers")
    if not sw_vers:
        return None
    values = {}
    for key, flag in (("product_name", "-productName"), ("product_version", "-productVersion"), ("build_version", "-buildVersion")):
        result = subprocess.run([sw_vers, flag], check=False, capture_output=True, text=True)
        values[key] = result.stdout.strip() if result.returncode == 0 else None
    return values


def _sysctl(name: str) -> str | None:
    binary = shutil.which("sysctl")
    if not binary:
        return None
    result = subprocess.run([binary, "-n", name], check=False, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return value or None


def _uname_machine() -> str | None:
    binary = shutil.which("uname")
    if not binary:
        return None
    result = subprocess.run([binary, "-m"], check=False, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _file_format(path: str) -> str | None:
    binary = shutil.which("file")
    if not binary or not path:
        return None
    result = subprocess.run([binary, "-b", path], check=False, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _cpu_architecture() -> dict:
    translated = _sysctl("sysctl.proc_translated")
    arm64_optional = _sysctl("hw.optional.arm64")
    process_machine = platform.machine()
    host_machine = process_machine
    if arm64_optional == "1":
        host_machine = "arm64"
    return {
        "host_machine": host_machine,
        "process_machine": process_machine,
        "process_translated": translated == "1",
        "processor": platform.processor() or None,
        "brand": _sysctl("machdep.cpu.brand_string"),
        "logical_cpus": os.cpu_count(),
        "uname_machine_from_this_process": _uname_machine(),
    }


def _memory() -> dict:
    total = _sysctl("hw.memsize")
    total_bytes = int(total) if total and total.isdigit() else None
    page_bytes = _vm_stat_page_size()
    free_pages = _vm_stat_pages("Pages free")
    speculative_pages = _vm_stat_pages("Pages speculative")
    available_bytes = None
    if page_bytes and free_pages is not None:
        available_bytes = page_bytes * (free_pages + (speculative_pages or 0))
    return {
        "total_bytes": total_bytes,
        "available_bytes_estimate": available_bytes,
        "available_bytes_method": "vm_stat free+speculative pages times the page size printed by vm_stat" if available_bytes is not None else None,
        "page_size_bytes": page_bytes,
    }


def _vm_stat_text() -> str | None:
    binary = shutil.which("vm_stat")
    if not binary:
        return None
    result = subprocess.run([binary], check=False, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    return result.stdout


def _vm_stat_page_size() -> int | None:
    text = _vm_stat_text()
    if not text:
        return None
    marker = "page size of "
    start = text.find(marker)
    if start < 0:
        return None
    digits = []
    for character in text[start + len(marker):]:
        if character.isdigit():
            digits.append(character)
        elif digits:
            break
    return int("".join(digits)) if digits else None


def _vm_stat_pages(label: str) -> int | None:
    text = _vm_stat_text()
    if not text:
        return None
    prefix = label + ":"
    for line in text.splitlines():
        if line.startswith(prefix):
            digits = "".join(character for character in line if character.isdigit())
            return int(digits) if digits else None
    return None


def _disk() -> dict:
    usage = shutil.disk_usage(Path.home())
    return {
        "path": str(Path.home()),
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
    }


def _optional_module(name: str) -> dict:
    spec = importlib.util.find_spec(name)
    if spec is None:
        return {"installed": False, "version": None}
    version = None
    try:
        module = __import__(name)
        version = getattr(module, "__version__", None)
    except Exception as exc:  # optional stack must not crash inspection
        return {"installed": True, "version": None, "import_error": type(exc).__name__}
    return {"installed": True, "version": version}


def _cuda_status() -> dict:
    if platform.system() == "Darwin":
        applicable = False
        reason = "This host is macOS. NVIDIA CUDA is not the local accelerator."
    else:
        applicable = True
        reason = None
    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None:
        return {"applicable": applicable, "available": None, "reason": reason or "PyTorch is not installed, so CUDA was not queried."}
    try:
        import torch
        available = bool(torch.cuda.is_available())
    except Exception as exc:
        return {"applicable": applicable, "available": None, "reason": f"PyTorch import failed: {type(exc).__name__}"}
    return {"applicable": applicable, "available": available, "reason": reason}


def _mps_status() -> dict:
    applicable = platform.system() == "Darwin"
    if importlib.util.find_spec("torch") is None:
        return {
            "applicable": applicable,
            "available": None,
            "reason": "PyTorch is not installed, so MPS was not queried.",
        }
    try:
        import torch
        available = bool(torch.backends.mps.is_available())
    except Exception as exc:
        return {"applicable": applicable, "available": None, "reason": f"PyTorch import failed: {type(exc).__name__}"}
    return {"applicable": applicable, "available": available, "reason": None}


def _llama_cpp() -> dict:
    found = {name: shutil.which(name) for name in LLAMA_BINARIES}
    present = {name: path for name, path in found.items() if path}
    return {
        "available": bool(present),
        "binaries": present,
        "searched": list(LLAMA_BINARIES),
        "scope": "PATH only. Existing installations outside PATH are not modified and may be unlisted.",
    }


def _huggingface_cache() -> dict:
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub = cache / "hub"
    names = []
    if hub.is_dir():
        names = sorted(path.name for path in hub.iterdir() if path.name.startswith("models--"))
    return {
        "path": str(cache),
        "exists": cache.exists(),
        "hub_model_dirs": names,
        "modified": False,
    }
