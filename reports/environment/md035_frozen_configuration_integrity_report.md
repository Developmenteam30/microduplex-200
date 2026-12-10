# MD-035 frozen configuration integrity report

Date: 2026-12-10. Starting commit: `42bc5194e71a2b2c0b22cd7d0c484ea5f85ab1c8`. The working tree was clean. MD-035 commit: `43d3345c827ba08572955a0850004932c821f376`.

## MD-029B

`_git_blob_sha256` in `tests/unit/test_md029b_checkpoint.py` now calls `canonical_blob_sha256`. It no longer reads only `HEAD`. An optional root argument lets tests use a temporary repository. The real project files are still the default.

`Md029bSourceIntegrityTests` does not load the checkpoint or run `evaluate_split`. `CheckpointValidationTests` was not run. Its `setUpClass` generates a dataset and evaluates the loaded checkpoint. That path does not call an optimizer, and this pass left it unexecuted.

## YAML

`frozen_report` hashes `configs/candidate_c_training.yaml` with `canonical_blob_sha256`. The result is `hashes["configs/candidate_c_training.yaml"]` and `yaml_unchanged`. Failures are stored in `source_errors` for that path, with the hash set to null.

`configuration_sha256` and `configuration_unchanged` still come from `configuration_hash()`. That function was not edited. The two checks can disagree: a dirty YAML file fails `yaml_unchanged` while the in-code fingerprint can remain unchanged.

The frozen YAML SHA-256 was established before it was written into `EXPECTED`:

1. `git cat-file blob HEAD:configs/candidate_c_training.yaml` at `42bc5194e71a2b2c0b22cd7d0c484ea5f85ab1c8`.
2. The blob is 907 bytes and contains LF, not CRLF.
3. SHA-256 of those bytes is `30a3db5cee680572b3752b0eea3e4486b6499d22f5d4bf10ec194c6b25b8f63b`.
4. Those bytes were written to a temporary file and passed to `load_config`.
5. `load_config` returned fingerprint `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220`, the same value as `configuration_hash()`.

The YAML file in the repository was not modified.

## MD-034 documentation

`docs/milestones/MD-034.md` and `reports/environment/md034_canonical_integrity_report.md` now name commit `42bc5194e71a2b2c0b22cd7d0c484ea5f85ab1c8`. The sentence that said no commit was created was removed. The recorded MD-034 test results were not rewritten and were not re-run for that correction.

## Tests executed

Command, from the repository root, with `.venv-windows-cpu` Python:

`python -m unittest tests.unit.test_md034_canonical_integrity tests.unit.test_md017_design tests.unit.test_md018_reactivation tests.unit.test_md019_reactivation tests.unit.test_md029b_checkpoint.Md029bSourceIntegrityTests tests.unit.test_md023_streaming.Md023StreamingTests.test_frozen_assets_package_and_training_gate tests.unit.test_md024_quantum.QuantumTests.test_assets_package_and_governance_stay_frozen tests.unit.test_md025_decoder.DecoderTests.test_assets_package_governance_and_page`

25 tests, 25 passed, 0 failed, 8.382s.

Not run: `CheckpointValidationTests` in `tests/unit/test_md029b_checkpoint.py`, and `tests/unit/test_md028_synthetic.py`.

## Frozen values

| Artifact | SHA-256 | Result |
| --- | --- | --- |
| d1 Git blob | `e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa` | match |
| Streaming adapter Git blob | `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953` | match |
| YAML Git blob | `30a3db5cee680572b3752b0eea3e4486b6499d22f5d4bf10ec194c6b25b8f63b` | match |
| Candidate C fingerprint | `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220` | match |
| EnCodec checkpoint | `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf` | match, 93,171,529 bytes |
| Canonical dataset | `f0ffe0e4ffd478fc0aa1b709e2e19f858430141fe0d508c3f4b516275977f216` | match |
| Canonical manifest | `edf35b3e7f4909e520bb2816a5ac21454d220c65dc799fc31e0582f1172e8fdb` | match |

## Authorization

`training_gate.evaluate` returned `DENY`. `training_authorized`, `training_allowed`, `recruitment_allowed`, and `external_dataset_downloads_enabled` were false. Consent `approved` and `legal_review_completed` were false.

No training script ran. No optimizer step ran. No dataset was downloaded. No one was recruited or recorded.

## Remaining limitation

`CheckpointValidationTests` still performs dataset generation and checkpoint evaluation in `setUpClass`. This pass did not execute that class, so its model-evaluation assertions were not rechecked. The source-hash calls inside it now use `canonical_blob_sha256`.
