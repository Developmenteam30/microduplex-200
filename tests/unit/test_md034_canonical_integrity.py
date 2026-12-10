"""Canonical Git blob checks for frozen sources. Fixtures stay outside the project tree."""

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.canonical_source import CanonicalSourceError, canonical_blob_sha256  # noqa: E402
from microduplex.candidate_c_config import configuration_hash, load_config  # noqa: E402
from microduplex.md023_integrity import EXPECTED, frozen_report, sha256_file  # noqa: E402

D1 = "microduplex/dialogue_d1.py"
ADAPTER = "microduplex/encodec_stream.py"
D1_SHA = "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa"
ADAPTER_SHA = "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953"
ENCODEC_SHA = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"
ENCODEC_BYTES = 93_171_529
DATASET_SHA = "f0ffe0e4ffd478fc0aa1b709e2e19f858430141fe0d508c3f4b516275977f216"
MANIFEST_SHA = "edf35b3e7f4909e520bb2816a5ac21454d220c65dc799fc31e0582f1172e8fdb"
CONFIG_SHA = "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220"
YAML = "configs/candidate_c_training.yaml"
YAML_SHA = "30a3db5cee680572b3752b0eea3e4486b6499d22f5d4bf10ec194c6b25b8f63b"
CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"


def _git(repo: Path, *args: str) -> None:
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": "md034",
            "GIT_AUTHOR_EMAIL": "md034@example.com",
            "GIT_COMMITTER_NAME": "md034",
            "GIT_COMMITTER_EMAIL": "md034@example.com",
        }
    )
    completed = subprocess.run(["git", *args], cwd=repo, env=env, capture_output=True, check=False)
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace")
        raise AssertionError(f"git {' '.join(args)} failed: {detail}")


def _blob(relative: str) -> bytes:
    completed = subprocess.run(
        ["git", "cat-file", "blob", f"HEAD:{relative}"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(completed.stderr.decode("utf-8", errors="replace"))
    return completed.stdout


class CanonicalIntegrityTests(unittest.TestCase):
    def test_crlf_working_tree_matches_lf_blob(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "core.autocrlf", "true")
            relative = "sample.py"
            (repo / relative).write_bytes(b"alpha\nbeta\n")
            _git(repo, "add", "--", relative)
            _git(repo, "commit", "-m", "lf")
            (repo / relative).write_bytes(b"alpha\r\nbeta\r\n")
            digest = canonical_blob_sha256(repo, relative)
            self.assertEqual(digest, hashlib.sha256(b"alpha\nbeta\n").hexdigest())
            self.assertNotEqual(digest, hashlib.sha256(b"alpha\r\nbeta\r\n").hexdigest())

    def test_uncommitted_edit_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "core.autocrlf", "true")
            relative = "sample.py"
            (repo / relative).write_bytes(b"alpha\n")
            _git(repo, "add", "--", relative)
            _git(repo, "commit", "-m", "base")
            (repo / relative).write_bytes(b"alpha\nedited\n")
            with self.assertRaises(CanonicalSourceError) as raised:
                canonical_blob_sha256(repo, relative)
            self.assertIn("differs from committed blob", str(raised.exception))

    def test_missing_git_fails_closed(self):
        with patch("microduplex.canonical_source.subprocess.run", side_effect=FileNotFoundError("git")):
            with self.assertRaises(CanonicalSourceError) as raised:
                canonical_blob_sha256(ROOT, D1)
        message = str(raised.exception).lower()
        self.assertIn("git unavailable", message)
        self.assertNotIn(D1_SHA, message)

    def test_missing_source_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(CanonicalSourceError) as raised:
                canonical_blob_sha256(Path(tmp), "missing.py")
        self.assertIn("missing frozen source: missing.py", str(raised.exception))

    def test_committed_frozen_sources_keep_their_hashes(self):
        self.assertEqual(canonical_blob_sha256(ROOT, D1), D1_SHA)
        self.assertEqual(canonical_blob_sha256(ROOT, ADAPTER), ADAPTER_SHA)
        self.assertEqual(EXPECTED[D1], D1_SHA)
        self.assertEqual(EXPECTED[ADAPTER], ADAPTER_SHA)

    def test_binary_artifacts_use_raw_bytes(self):
        self.assertEqual(CHECKPOINT.stat().st_size, ENCODEC_BYTES)
        self.assertEqual(sha256_file(CHECKPOINT), ENCODEC_SHA)
        dataset = ROOT / "artifacts" / "md029b5" / "dataset.pt"
        manifest = ROOT / "artifacts" / "md029b5" / "manifest.json"
        self.assertEqual(sha256_file(dataset), DATASET_SHA)
        self.assertEqual(sha256_file(manifest), MANIFEST_SHA)
        payload = b"\x00\r\n\xffbinary"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blob.bin"
            path.write_bytes(payload)
            self.assertEqual(sha256_file(path), hashlib.sha256(payload).hexdigest())
            self.assertNotEqual(sha256_file(path), hashlib.sha256(b"\x00\n\xffbinary").hexdigest())

    def test_frozen_report_on_clean_checkout(self):
        report = frozen_report()
        self.assertEqual(report["hashes"][D1], D1_SHA)
        self.assertEqual(report["hashes"][ADAPTER], ADAPTER_SHA)
        self.assertTrue(report["dialogue_d1_unchanged"])
        self.assertTrue(report["adapter_unchanged"])
        self.assertTrue(report["checkpoint_unchanged"])
        self.assertTrue(report["configuration_unchanged"])
        self.assertEqual(report["hashes"]["encodec_checkpoint"], ENCODEC_SHA)
        self.assertEqual(report["checkpoint_bytes"], ENCODEC_BYTES)
        self.assertIsNone(report["source_errors"][D1])
        self.assertIsNone(report["source_errors"][ADAPTER])
        self.assertEqual(configuration_hash(), CONFIG_SHA)
        self.assertEqual(report["hashes"]["configuration_sha256"], CONFIG_SHA)
        self.assertEqual(report["hashes"][YAML], YAML_SHA)
        self.assertTrue(report["yaml_unchanged"])
        self.assertIsNone(report["source_errors"][YAML])

    def test_modified_frozen_source_is_not_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "core.autocrlf", "true")
            for relative in (D1, ADAPTER, YAML):
                path = repo / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(_blob(relative))
                _git(repo, "add", "--", relative)
            _git(repo, "commit", "-m", "frozen copies")
            clean = frozen_report(repo)
            self.assertTrue(clean["dialogue_d1_unchanged"])
            self.assertTrue(clean["adapter_unchanged"])
            target = repo / D1
            target.write_bytes(target.read_bytes() + b"\n# edited\n")
            dirty = frozen_report(repo)
            self.assertFalse(dirty["dialogue_d1_unchanged"])
            self.assertIsNone(dirty["hashes"][D1])
            self.assertIn("differs from committed blob", dirty["source_errors"][D1])
            self.assertTrue(dirty["adapter_unchanged"])
            self.assertEqual(dirty["hashes"][ADAPTER], ADAPTER_SHA)
            self.assertTrue(dirty["yaml_unchanged"])
            self.assertEqual(dirty["hashes"][YAML], YAML_SHA)
            self.assertTrue(dirty["configuration_unchanged"])

    def test_yaml_blob_matches_frozen_hash_and_loads(self):
        blob = _blob(YAML)
        self.assertEqual(hashlib.sha256(blob).hexdigest(), YAML_SHA)
        self.assertEqual(canonical_blob_sha256(ROOT, YAML), YAML_SHA)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate_c_training.yaml"
            path.write_bytes(blob)
            loaded = load_config(path)
        self.assertEqual(loaded["configuration_sha256"], CONFIG_SHA)
        self.assertEqual(configuration_hash(), CONFIG_SHA)

    def test_crlf_yaml_matches_canonical_blob(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "core.autocrlf", "true")
            path = repo / YAML
            path.parent.mkdir(parents=True, exist_ok=True)
            blob = _blob(YAML)
            path.write_bytes(blob)
            _git(repo, "add", "--", YAML)
            _git(repo, "commit", "-m", "yaml")
            path.write_bytes(blob.replace(b"\n", b"\r\n"))
            self.assertEqual(canonical_blob_sha256(repo, YAML), YAML_SHA)

    def test_modified_yaml_is_not_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-b", "main")
            for relative in (D1, ADAPTER, YAML):
                path = repo / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(_blob(relative))
                _git(repo, "add", "--", relative)
            _git(repo, "commit", "-m", "base")
            target = repo / YAML
            target.write_bytes(target.read_bytes() + b"\n# edited\n")
            report = frozen_report(repo)
            self.assertFalse(report["yaml_unchanged"])
            self.assertIsNone(report["hashes"][YAML])
            self.assertIn("differs from committed blob", report["source_errors"][YAML])
            self.assertTrue(report["dialogue_d1_unchanged"])
            self.assertTrue(report["configuration_unchanged"])
            self.assertEqual(report["hashes"]["configuration_sha256"], CONFIG_SHA)

    def test_missing_yaml_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-b", "main")
            for relative in (D1, ADAPTER):
                path = repo / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(_blob(relative))
                _git(repo, "add", "--", relative)
            _git(repo, "commit", "-m", "sources only")
            report = frozen_report(repo)
        self.assertFalse(report["yaml_unchanged"])
        self.assertIsNone(report["hashes"][YAML])
        self.assertIn("missing frozen source", report["source_errors"][YAML])

    def test_missing_git_does_not_report_sources_unchanged(self):
        with patch("microduplex.canonical_source.subprocess.run", side_effect=FileNotFoundError("git")):
            report = frozen_report()
        self.assertFalse(report["dialogue_d1_unchanged"])
        self.assertFalse(report["adapter_unchanged"])
        self.assertFalse(report["yaml_unchanged"])
        self.assertIsNone(report["hashes"][D1])
        self.assertIsNone(report["hashes"][ADAPTER])
        self.assertIsNone(report["hashes"][YAML])
        self.assertIn("git unavailable", report["source_errors"][YAML])
        self.assertEqual(report["hashes"]["configuration_sha256"], CONFIG_SHA)
        self.assertTrue(report["configuration_unchanged"])
        self.assertEqual(report["hashes"]["encodec_checkpoint"], ENCODEC_SHA)


if __name__ == "__main__":
    unittest.main()
