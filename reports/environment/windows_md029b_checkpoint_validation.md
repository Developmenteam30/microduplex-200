# MD-029B Windows checkpoint validation

Date of this run: 2026-12-10. CPU only. No training or optimizer step.

Verdict: dataset regeneration does not reproduce the MD-028 fingerprint. The other independent checks pass. MD-029B does not pass.

## Environment

| Item | Value |
| --- | --- |
| OS | Windows-11-10.0.26200-SP0 |
| Python | 3.12.10 |
| Interpreter | `D:\Projects\microduplex-200\.venv-windows-cpu\Scripts\python.exe` |
| torch | 2.11.0+cpu |
| torch.version.cuda | None |
| torch.cuda.is_available() | False |
| torchaudio | 2.11.1+cpu |
| encodec | 0.1.1 |
| numpy | 2.5.5 |
| Threads | 4 |
| MD-028 torch | 2.2.2 |

## Corrected baseline check

The checkpoint metadata field `baseline_fingerprint` is the historical identity. It equals `91de50bc32501a930bc60c7b5c8a644005c906d23e58724c363cbbc5c2fd5cd9`.

The fresh Windows Candidate C fingerprint is `15e4851c2817d80bd9c441ab004035b640ad0beb4bc6fd481de09aae4ad0658e`. It has 3,982,720 parameters. Its fingerprint and state were unchanged by the load and by evaluation. This value is not compared with the historical fingerprint.

The loaded trained fingerprint is `490aefcca8ed284c33b25e2c3b2a4d0c42a453c509b36aea5ecaac9ba56090a3`.

Maximum absolute state difference from the Windows baseline to the loaded checkpoint: 0.03301271051168442.

## Checkpoint and metadata

`checkpoints/experiments/md028_candidate_c_synthetic/checkpoint.pt`

| When | Bytes | SHA-256 |
| --- | --- | --- |
| Before load | 15,952,034 | `8cd57e5ad58a956bbf857a7832faa172c7f0c39bc4ed82bc893517f1d0f5a339` |
| After validation | 15,952,034 | `8cd57e5ad58a956bbf857a7832faa172c7f0c39bc4ed82bc893517f1d0f5a339` |

| Field | Value |
| --- | --- |
| format | `md028-synthetic-experiment-1` |
| synthetic | true |
| real_data | false |
| real_training_executed | false |
| natural_speech | false |
| language_competence | false |
| architecture | `c_compact` |
| configuration_sha256 | `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220` |
| state_sha256 | `490aefcca8ed284c33b25e2c3b2a4d0c42a453c509b36aea5ecaac9ba56090a3` |
| baseline_fingerprint | `91de50bc32501a930bc60c7b5c8a644005c906d23e58724c363cbbc5c2fd5cd9` |
| dataset_fingerprint | `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af` |

## Dataset regeneration

`generate_dataset()` produced 12 examples, 8 train and 4 validation.

Regenerated fingerprint: `9f57709be22d31a2aa6b6de2f6bcf9e0b77ccf34d2eb189f0655cfc6b316edf2`

Expected fingerprint: `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af`

A second call returned the same regenerated fingerprint. The expected value was left unchanged. Activity and turn labels are produced by the pattern code. The hashed tensors also include EnCodec tokens, so this mismatch is in the encoded tokens.

## Evaluation

`evaluate_split()` left the model in evaluation mode. Losses and token accuracy are finite. Deltas are this run minus the MD-028 final figures. The examples are the regenerated set above.

| Split | Loss | Loss delta | Token accuracy | Accuracy delta |
| --- | --- | --- | --- | --- |
| Train | 7.242167294025421 | 3.933906555175781e-06 | 0.3314583333333333 | 0 |
| Validation | 7.309709787368774 | 0 | 0.22104166666666664 | 0 |

Train terms: codes 6.726899445056915 (delta 1.3113021850585938e-06), user activity 0.6550227925181389 (delta 1.570582389831543e-05), companion activity 0.6302685365080833 (delta -9.804964065551758e-06), turn 1.2910477966070175 (delta 7.137656211853027e-06). Distill, overlap, interruption, and backchannel are 0.

Validation terms: codes 6.7770984172821045 (delta 0), user activity 0.6680367887020111 (delta 1.4901161193847656e-08), companion activity 0.667257085442543 (delta 0), turn 1.3277632296085358 (delta 5.960464477539063e-08). Distill, overlap, interruption, and backchannel are 0.

Repeated inference on `both_silence`: maximum absolute logit difference 0.0. The trained fingerprint was unchanged.

## Frozen assets and governance

EnCodec `C:\Users\USER\.cache\torch\hub\checkpoints\encodec_24khz-d7cc33bc.th` stayed 93,171,529 bytes with SHA-256 `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`.

d1 stayed at 26,114,816 parameters and fingerprint `c10b5729daf6d389eb74d57c98ac106d97b6d45064a1d2d9cf050525e81c29a0`. Git blob SHA-256 of `microduplex/dialogue_d1.py` is `e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa`. Git blob SHA-256 of `microduplex/encodec_stream.py` is `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953`.

`training_allowed` is false. `recruitment_allowed` is false.

## Tests

```
$env:PYTHONPATH = "D:\Projects\microduplex-200"
D:\Projects\microduplex-200\.venv-windows-cpu\Scripts\python.exe -m unittest tests.unit.test_md029b_checkpoint -v
```

`Ran 8 tests in 5.200s` — `FAILED (failures=1)`.

Failed test: `test_dataset_regeneration`.

Passed tests: checkpoint integrity and loading, historical metadata provenance, current-machine baseline immutability, train evaluation, validation evaluation, deterministic inference, frozen assets and governance.

Loading EnCodec printed a PyTorch `FutureWarning` for deprecated `weight_norm`.
