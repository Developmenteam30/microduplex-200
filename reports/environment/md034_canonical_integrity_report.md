# MD-034 canonical integrity report

Date: 2026-12-10. Starting commit: `11d284f58c8a85a5c87963fb571457122f2f5381`. MD-034 commit: `42bc5194e71a2b2c0b22cd7d0c484ea5f85ab1c8`.

## Root cause

`frozen_report` hashed `microduplex/dialogue_d1.py` and `microduplex/encodec_stream.py` from the working tree. Git’s clean filter stores LF. `core.autocrlf` is true and the repository has no `.gitattributes`, so a Windows checkout is CRLF. The raw SHA-256 of that checkout does not equal the frozen blob SHA-256. The files themselves were already the committed sources.

## Implementation

`canonical_blob_sha256` in `microduplex/canonical_source.py`:

1. Rejects a missing file and an unsafe path.
2. Computes the working-tree blob id with `git hash-object --path=<path>`.
3. Requires `git rev-parse HEAD:<path>` to be the same id.
4. SHA-256s the bytes from `git cat-file blob`.
5. Raises `CanonicalSourceError` if Git is missing or any command fails. It does not hash the raw file instead.

`frozen_report` in `microduplex/md023_integrity.py` uses that helper for d1 and the streaming adapter. A failure leaves the hash null, the unchanged flag false, and the message in `source_errors`. Checkpoint bytes still go through `sha256_file`. `configuration_hash()` still hashes the in-code Candidate C dictionary. That function was not edited.

`tests/unit/test_md019_reactivation.py` imports the helper and no longer has its own copy.

## Files changed

- `microduplex/canonical_source.py`
- `microduplex/md023_integrity.py`
- `tests/unit/test_md019_reactivation.py`
- `tests/unit/test_md034_canonical_integrity.py`
- `docs/milestones/MD-034.md`
- `reports/environment/md034_canonical_integrity_report.md`

`dialogue_d1.py`, `encodec_stream.py`, the checkpoint, the dataset, the manifest, `training_gate.py`, and `project_gate.py` were not modified.

## Tests executed

Command, from the repository root, with `.venv-windows-cpu` Python:

`python -m unittest tests.unit.test_md034_canonical_integrity tests.unit.test_md017_design tests.unit.test_md018_reactivation tests.unit.test_md019_reactivation`

12 tests, 12 passed, 0 failed, 2.813s.

| Test | Result |
| --- | --- |
| CRLF working tree matches the LF blob | passed |
| Uncommitted edit fails and does not return a hash | passed |
| Missing Git raises `CanonicalSourceError` | passed |
| Missing source file raises `CanonicalSourceError` | passed |
| Committed d1 and adapter hashes match the frozen values | passed |
| Checkpoint, dataset, and manifest use raw SHA-256; a binary fixture is not newline-normalized | passed |
| `frozen_report()` on this checkout reports both sources unchanged | passed |
| A modified copy in a temporary repository is not reported unchanged | passed |
| MD-017, MD-018, and MD-019 | passed |

Existing `frozen_report` callers, one method each, without an optimizer step:

`python -m unittest tests.unit.test_md023_streaming.Md023StreamingTests.test_frozen_assets_package_and_training_gate`

1 test, passed, 0.394s.

`python -m unittest tests.unit.test_md024_quantum.QuantumTests.test_assets_package_and_governance_stay_frozen tests.unit.test_md025_decoder.DecoderTests.test_assets_package_governance_and_page`

The first attempt also named a nonexistent `StreamingTests` class, which produced one loader error. The two named methods passed. The corrected MD-023 command above is the one that passed.

`tests/unit/test_md028_synthetic.py` was not run. It applies an optimizer step.

## Frozen values checked by those tests

| Artifact | SHA-256 | Result |
| --- | --- | --- |
| d1 Git blob | `e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa` | match |
| Streaming adapter Git blob | `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953` | match |
| EnCodec checkpoint | `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf` | match, 93,171,529 bytes |
| Canonical dataset | `f0ffe0e4ffd478fc0aa1b709e2e19f858430141fe0d508c3f4b516275977f216` | match |
| Canonical manifest | `edf35b3e7f4909e520bb2816a5ac21454d220c65dc799fc31e0582f1172e8fdb` | match |
| Candidate C configuration | `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220` | match |

## Authorization

A separate read of `training_gate.evaluate` and `project_gate.project_status` printed `DENY`, with `training_authorized`, `training_allowed`, `recruitment_allowed`, and `external_dataset_downloads_enabled` false. Consent `approved` and `legal_review_completed` are false.

No training script ran. No dataset was downloaded. No publisher was contacted. No recruitment or recording ran.

## Remaining limitation

`tests/unit/test_md029b_checkpoint.py` still hashes `HEAD` through `git cat-file` and does not also compare `git hash-object` of the working tree. The production report and the MD-019 test now share `canonical_blob_sha256`. The YAML file hash inside `frozen_report` is still a raw file hash. The configuration fingerprint is the hash of the in-code dictionary, not a text-normalized YAML file.
