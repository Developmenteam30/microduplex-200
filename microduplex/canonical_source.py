"""SHA-256 of a source file as Git would commit it.

Frozen Python sources are compared as canonical blobs. A CRLF working tree
matches when Git's clean filter restores the committed bytes. An uncommitted
edit, a missing file, or a missing Git command fails closed. This module does
not hash the raw working-tree bytes of those sources.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


class CanonicalSourceError(RuntimeError):
    """Canonical Git blob verification failed."""


def canonical_blob_sha256(root: Path, relative: str) -> str:
    """Return the SHA-256 of the canonical blob for `relative` inside `root`."""
    root = Path(root)
    relative = _relative(relative)
    path = root / relative
    if not path.is_file():
        raise CanonicalSourceError(f"missing frozen source: {relative}")
    work_oid = _git_text(root, ["hash-object", f"--path={relative}", "--", relative], relative, "hash-object")
    head_oid = _git_text(root, ["rev-parse", f"HEAD:{relative}"], relative, "rev-parse")
    if work_oid != head_oid:
        raise CanonicalSourceError(
            f"{relative} working-tree canonical blob {work_oid} differs from committed blob {head_oid}"
        )
    blob = _git_bytes(root, ["cat-file", "blob", work_oid], relative, "cat-file")
    return hashlib.sha256(blob).hexdigest()


def _relative(relative: str) -> str:
    text = relative.replace("\\", "/").strip()
    if not text or text.startswith("/") or ".." in Path(text).parts:
        raise CanonicalSourceError(f"refusing unsafe source path: {relative}")
    return text


def _git_text(root: Path, args: list[str], relative: str, command: str) -> str:
    text = _git(root, args, relative, command).stdout.decode("utf-8").strip()
    if not text:
        raise CanonicalSourceError(f"git {command} returned an empty result for {relative}")
    return text


def _git_bytes(root: Path, args: list[str], relative: str, command: str) -> bytes:
    return _git(root, args, relative, command).stdout


def _git(root: Path, args: list[str], relative: str, command: str) -> subprocess.CompletedProcess:
    try:
        completed = subprocess.run(["git", *args], cwd=root, capture_output=True, check=False)
    except OSError as exc:
        raise CanonicalSourceError(f"git unavailable while checking {relative}: {exc}") from exc
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip() or "no stderr"
        raise CanonicalSourceError(f"git {command} failed for {relative}: {detail}")
    return completed
