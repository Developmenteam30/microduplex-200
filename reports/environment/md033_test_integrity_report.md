# MD-033 test integrity report

Date: 2026-12-10. Starting commit: `1f7aefa0f0775b692a650dffdd8e5f66063a50d2`.

Verdict: `TEST_INTEGRITY_VERIFIED — REAL_DATA_GATE_DENY`

## Why the raw hash failed

`tests/unit/test_md019_reactivation.py` used `hashlib.sha256(path.read_bytes())` on `microduplex/dialogue_d1.py` and `microduplex/encodec_stream.py`. Git stores those files as LF blobs. This checkout rewrites the working tree to CRLF. The CRLF SHA-256 of `dialogue_d1.py` was `5cdbfc59c6e2b1d29b8086fff27fb4191861cf118d60c4f4490919b5055ee813`. The frozen value is the SHA-256 of the Git blob, `e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa`. The source file was not wrong, and it was not rewritten.

## Canonical blob check

`canonical_git_blob_sha256` in the same test:

1. Fails if the path is missing.
2. Runs `git hash-object --path=<repository-relative-path> -- <path>` so Git's clean filter produces the blob id of the working tree.
3. Runs `git rev-parse HEAD:<path>` and fails if that committed id differs. A local edit is not ignored.
4. Runs `git cat-file blob <id>` and returns the SHA-256 of those bytes.
5. Fails if Git is missing or any of those commands fails. Nothing is skipped.

Both files matched. Blob ids were `eeef8cecfd0a0e619d8e285946e4f202e2ba6fe6` for d1 and `3df192aa8bfbe1783b80113968b6857a73115e6c` for the streaming adapter. Those ids are Git object ids. The frozen values below are the SHA-256 of the blob bytes.

## Training script

`test_development_commands_are_not_rejected_for_the_hold` no longer runs `scripts/train_codec.py`. It calls `evaluate(ROOT)` and `request_training(ROOT)`. The decision is `DENY`, `training_authorized` is false, `bypass_accepted` is false, `real_training_executed` is false, and `TrainingDenied` reports `NOT_GRANTED`. `reports/md019_final_verdict.json` still records `candidate_c_optimizer_steps` as 0. `reports/md019_not_a_run.json` was not created.

`scripts/report_project_hold.py` still runs in that test. It is a status command. It exited 0 and did not change `reports/md003a5_project_status.json`.

## Commands and results

Unit tests, using `.venv-windows-cpu` Python from the repository root:

`python -m unittest tests.unit.test_md017_design tests.unit.test_md018_reactivation tests.unit.test_md019_reactivation`

Ran 4 tests in 0.488s. OK. 4 passed, 0 failed.

A second command imported `canonical_git_blob_sha256`, `training_gate.evaluate`, and `project_gate.project_status`.

| Check | Result |
| --- | --- |
| d1 Git blob SHA-256 | `e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa` |
| Streaming adapter Git blob SHA-256 | `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953` |
| EnCodec SHA-256 | `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf` |
| EnCodec size | 93,171,529 bytes |
| Canonical dataset SHA-256 | `f0ffe0e4ffd478fc0aa1b709e2e19f858430141fe0d508c3f4b516275977f216` |
| Canonical manifest SHA-256 | `edf35b3e7f4909e520bb2816a5ac21454d220c65dc799fc31e0582f1172e8fdb` |
| Training gate | `DENY` |
| `training_authorized` | false |
| `bypass_accepted` | false |
| `real_training_executed` | false |
| `training_allowed` | false |
| `recruitment_allowed` | false |
| `recording_ingestion_allowed` | false |
| `dataset_acceptance_allowed` | false |
| `external_dataset_downloads_enabled` | false |
| Consent `approved` | false |
| Consent `legal_review_completed` | false |

Only G3 passed. G1, G2, G4, G5, G6, G7, G8, and G9 stayed false. Candidate C configuration hash stayed `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220`. Project status stayed `PROJECT_ACTIVE`. The MD-032 register still has four `CANDIDATE_REMAINS_BLOCKED` rows.

No training entry point was invoked in this milestone. `training_gate.py`, `project_gate.py`, and `datasets/collection/consent_review.json` were not edited.

## Remaining limitation

`microduplex/md023_integrity.py` still hashes those two source files with raw working-tree bytes. This milestone did not change that module. The corrected comparison is the one in `tests/unit/test_md019_reactivation.py`. Other tests that read only `git cat-file blob HEAD:<path>` still do not, by themselves, notice an uncommitted edit.
