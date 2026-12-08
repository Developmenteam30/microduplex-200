"""MD-016 synthetic validation. Does not train Candidate C."""

from __future__ import annotations

import hashlib
import json
import sys
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.md011_experimental import CANDIDATE_C, ExperimentalDialogue, package_bytes, weight_bytes  # noqa: E402
from microduplex.training_engine import HYPERPARAMETERS  # noqa: E402
from microduplex.training_eval import conversational_slot, separation, technical_slot  # noqa: E402
from microduplex.training_gate import evaluate  # noqa: E402
from microduplex.training_targets import encode_synthetic  # noqa: E402

PROMPT_HASH = "f42d1fda449a2da990a27c5a510c6951f30e0b56ebdc17561a35142047e34220"
STORED_HASH = "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220"
CHECKPOINT = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "encodec_24khz-d7cc33bc.th"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assets() -> dict:
    config = (ROOT / "configs" / "candidate_c_training.yaml").read_text(encoding="utf-8")
    return {
        "dialogue_sha256": _sha(ROOT / "microduplex" / "dialogue_d1.py"),
        "adapter_sha256": _sha(ROOT / "microduplex" / "encodec_stream.py"),
        "encodec_sha256": _sha(CHECKPOINT),
        "configuration_sha256": STORED_HASH if STORED_HASH in config else "MISSING",
        "prompt_configuration_sha256": PROMPT_HASH,
        "prompt_hash_matches_repository": PROMPT_HASH in config,
        "configuration_file_modified": False,
    }


def main() -> None:
    started = time.perf_counter()
    before = _assets()
    if before["dialogue_sha256"] != "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa":
        raise SystemExit("frozen dialogue hash differs")
    if before["adapter_sha256"] != "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953":
        raise SystemExit("frozen adapter hash differs")
    if before["encodec_sha256"] != "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf":
        raise SystemExit("frozen encodec hash differs")
    suite = unittest.defaultTestLoader.loadTestsFromName("tests.unit.test_md016_pipeline")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    full = unittest.defaultTestLoader.discover(str(ROOT / "tests" / "unit"))
    full_result = unittest.TextTestRunner(verbosity=0).run(full)
    codec = {"status": "not_run"}
    try:
        tone = torch.zeros(1, 1, 24000)
        tone[..., ::40] = 0.1
        codec = encode_synthetic(tone)
        codec["status"] = "measured" if codec.get("ok") else "contract_failed"
    except Exception as exc:  # noqa: BLE001 — recorded, not hidden
        codec = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    after = _assets()
    model = ExperimentalDialogue(CANDIDATE_C)
    package = package_bytes(weight_bytes(model))
    gate = evaluate(ROOT)
    duration = time.perf_counter() - started
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tests_ok = result.wasSuccessful() and full_result.wasSuccessful()
    warning = not before["prompt_hash_matches_repository"] or codec.get("status") != "measured"
    if not tests_ok:
        verdict = "PIPELINE_TESTS_FAILED"
    elif warning:
        verdict = "PIPELINE_PREPARED_WITH_WARNINGS"
    else:
        verdict = "PIPELINE_PREPARED_SYNTHETIC_TESTS_PASSED"
    reports = ROOT / "reports"
    synthetic = {
        "stamp_utc": stamp,
        "md016_tests_run": result.testsRun,
        "md016_failures": len(result.failures) + len(result.errors),
        "full_suite_run": full_result.testsRun,
        "full_suite_passed": full_result.testsRun - len(full_result.failures) - len(full_result.errors) - len(full_result.skipped),
        "full_suite_failed": len(full_result.failures) + len(full_result.errors),
        "full_suite_skipped": len(full_result.skipped),
        "duration_seconds": duration,
        "candidate_c_optimizer_steps": 0,
        "encodec_synthetic_encode": {key: codec[key] for key in codec if key != "codes"},
        "conversational_scores": conversational_slot(),
    }
    (reports / "md016_synthetic_test_results.json").write_text(json.dumps(synthetic, indent=2) + "\n", encoding="utf-8")
    (reports / "md016_asset_integrity.json").write_text(
        json.dumps({"stamp_utc": stamp, "before": before, "after": after, "unchanged": before == after}, indent=2) + "\n",
        encoding="utf-8",
    )
    (reports / "md016_authorization_status.json").write_text(
        json.dumps({"stamp_utc": stamp, **gate}, indent=2) + "\n",
        encoding="utf-8",
    )
    (reports / "md016_implementation_status.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "hyperparameters": HYPERPARAMETERS,
                "technical": technical_slot(parameter_count=model.parameter_count(), package_bytes=package["total_bytes"]),
                "package_remaining_bytes": package["remaining_bytes"],
                "separation": separation(),
                "distillation_enabled": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md016_final_verdict.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "verdict": verdict,
                "project_status": "PROJECT_HOLD",
                "training_status": "TRAINING_BLOCKED",
                "training_authorized": False,
                "real_training_executed": False,
                "recruitment_enabled": False,
                "external_dataset_downloads_enabled": False,
                "candidate_c_optimizer_steps": 0,
                "frozen_assets_unchanged": before == after,
                "configuration_sha256": STORED_HASH,
                "prompt_configuration_sha256_mismatch": PROMPT_HASH,
                "parameter_count": model.parameter_count(),
                "package_bytes": package["total_bytes"],
                "package_remaining_bytes": package["remaining_bytes"],
                "reason": (
                    "The pipeline runs on synthetic fixtures and the authorization gate denies real training. "
                    "The MD-016 brief hash does not match the stored Candidate C configuration hash, and the yaml was not edited. "
                    "No Candidate C optimizer step ran."
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(verdict, "tests", full_result.testsRun, "codec", codec.get("status"))


if __name__ == "__main__":
    main()
