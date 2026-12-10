"""MD-019: the blanket hold is removed. Training stays unauthorized."""

import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.candidate_c_config import configuration_hash  # noqa: E402
from microduplex.project_gate import (  # noqa: E402
    development_allowed,
    external_downloads_enabled,
    operation_allowed,
    project_status,
    real_dataset_processing_allowed,
    synthetic_testing_enabled,
)
from microduplex.training_gate import TrainingDenied, evaluate, request_training  # noqa: E402

CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"
CONFIG_HASH = "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_text(completed: subprocess.CompletedProcess, relative: str, command: str) -> str:
    if completed.returncode != 0:
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise AssertionError(f"git {command} failed for {relative}: {detail or 'no stderr'}")
    text = completed.stdout.decode("utf-8").strip()
    if not text:
        raise AssertionError(f"git {command} returned an empty result for {relative}")
    return text


def canonical_git_blob_sha256(relative: str) -> str:
    """SHA-256 of Git's canonical blob for a working-tree file.

    `git hash-object --path` applies the same clean filters Git uses on commit,
    so CRLF in the working tree does not change the blob. The result must also
    equal `HEAD:<path>`; a local edit fails that comparison instead of being ignored.
    """
    path = ROOT / relative
    if not path.is_file():
        raise AssertionError(f"missing frozen source: {relative}")
    try:
        work = subprocess.run(
            ["git", "hash-object", f"--path={relative}", "--", relative],
            cwd=ROOT,
            capture_output=True,
            check=False,
        )
        head = subprocess.run(
            ["git", "rev-parse", f"HEAD:{relative}"],
            cwd=ROOT,
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        raise AssertionError(f"git unavailable while checking {relative}: {exc}") from exc
    work_oid = _git_text(work, relative, "hash-object")
    head_oid = _git_text(head, relative, "rev-parse")
    if work_oid != head_oid:
        raise AssertionError(
            f"{relative} working-tree canonical blob {work_oid} differs from committed blob {head_oid}"
        )
    blob = subprocess.run(
        ["git", "cat-file", "blob", work_oid],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if blob.returncode != 0:
        detail = blob.stderr.decode("utf-8", errors="replace").strip()
        raise AssertionError(f"git cat-file failed for {relative} blob {work_oid}: {detail or 'no stderr'}")
    return hashlib.sha256(blob.stdout).hexdigest()


class Md019ReactivationTests(unittest.TestCase):
    def test_project_is_active_and_restricted_work_stays_closed(self):
        with patch.dict(os.environ, {"MD019_AUTHORIZE_TRAINING": "1", "MD019_PROJECT_STATUS": "PROJECT_HOLD"}):
            self._assert_project_stays_closed_despite_environment()

    def _assert_project_stays_closed_despite_environment(self):
        status = project_status()
        self.assertEqual(status["status"], "PROJECT_ACTIVE")
        self.assertFalse(status["project_hold"])
        self.assertTrue(development_allowed())
        self.assertTrue(synthetic_testing_enabled())
        self.assertTrue(status["engineering_work_enabled"])
        self.assertFalse(operation_allowed("recruitment"))
        self.assertFalse(operation_allowed("recording_ingestion"))
        self.assertFalse(operation_allowed("dataset_acceptance"))
        self.assertFalse(operation_allowed("md003b_training"))
        self.assertFalse(external_downloads_enabled())
        self.assertFalse(real_dataset_processing_allowed())
        self.assertFalse(status["training_allowed"])
        self.assertTrue(all(item["complete"] is False for item in status["blockers"]))
        report = evaluate(ROOT)
        self.assertEqual(report["decision"], "DENY")
        self.assertEqual(report["project_status"], "PROJECT_ACTIVE")
        self.assertFalse(report["training_authorized"])
        self.assertFalse(report["bypass_accepted"])
        passed = {row["id"]: row["passed"] for row in report["gates"]}
        self.assertEqual(passed["G3"], True)
        for gate_id in ("G1", "G2", "G4", "G5", "G6", "G7", "G8", "G9"):
            self.assertIs(passed[gate_id], False)
        with self.assertRaises(TrainingDenied):
            request_training(ROOT)
        self.assertEqual(configuration_hash(), CONFIG_HASH)
        self.assertEqual(canonical_git_blob_sha256("microduplex/dialogue_d1.py"), "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa")
        self.assertEqual(canonical_git_blob_sha256("microduplex/encodec_stream.py"), "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953")
        self.assertEqual(_sha(CHECKPOINT), "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf")
        self.assertEqual(CHECKPOINT.stat().st_size, 93_171_529)
        self.assertEqual(_sha(ROOT / "artifacts" / "md029b5" / "dataset.pt"), "f0ffe0e4ffd478fc0aa1b709e2e19f858430141fe0d508c3f4b516275977f216")
        self.assertEqual(_sha(ROOT / "artifacts" / "md029b5" / "manifest.json"), "edf35b3e7f4909e520bb2816a5ac21454d220c65dc799fc31e0582f1172e8fdb")
        verdict = json.loads((ROOT / "reports" / "md019_final_verdict.json").read_text(encoding="utf-8"))
        self.assertEqual(verdict["verdict"], "PROJECT_REACTIVATED_HOLD_REMOVED")
        self.assertEqual(verdict["candidate_c_optimizer_steps"], 0)
        self.assertNotIn("optimizer.step", (ROOT / "scripts" / "md019_status.py").read_text(encoding="utf-8"))

    def test_development_commands_are_not_rejected_for_the_hold(self):
        historical = _sha(ROOT / "reports" / "md003a5_project_status.json")
        held = subprocess.run(
            [sys.executable, "scripts/report_project_hold.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(held.returncode, 0, held.stderr)
        self.assertIn("PROJECT_ACTIVE", held.stdout)
        self.assertEqual(_sha(ROOT / "reports" / "md003a5_project_status.json"), historical)
        report = evaluate(ROOT)
        self.assertEqual(report["decision"], "DENY")
        self.assertFalse(report["training_authorized"])
        self.assertFalse(report["bypass_accepted"])
        self.assertFalse(report["real_training_executed"])
        with self.assertRaises(TrainingDenied) as raised:
            request_training(ROOT)
        self.assertIn("NOT_GRANTED", str(raised.exception))
        verdict = json.loads((ROOT / "reports" / "md019_final_verdict.json").read_text(encoding="utf-8"))
        self.assertEqual(verdict["candidate_c_optimizer_steps"], 0)
        self.assertFalse((ROOT / "reports" / "md019_not_a_run.json").exists())


if __name__ == "__main__":
    unittest.main()
