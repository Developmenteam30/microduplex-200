# MD-029B Windows checkpoint validation

Date of this run: 2026-12-10. CPU only. No training.

Verdict: `BLOCKED`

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

## Checkpoint file

`checkpoints/experiments/md028_candidate_c_synthetic/checkpoint.pt`

| When | Bytes | SHA-256 |
| --- | --- | --- |
| Before `load_experiment()` | 15,952,034 | `8cd57e5ad58a956bbf857a7832faa172c7f0c39bc4ed82bc893517f1d0f5a339` |
| After the stopped run | 15,952,034 | `8cd57e5ad58a956bbf857a7832faa172c7f0c39bc4ed82bc893517f1d0f5a339` |

Both match the expected file identity. The file was not rewritten.

## Loader and metadata

`load_experiment()` restored the checkpoint.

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
| parameter count | 3,982,720 |

The live configuration hash equals the stored hash. The loaded weight fingerprint equals the expected trained fingerprint.

## Baseline failure

`new_candidate()` uses `reset_deterministic()` and `torch.randn` with a CPU generator.

| Item | Fingerprint |
| --- | --- |
| This machine, torch 2.11.0+cpu | `15e4851c2817d80bd9c441ab004035b640ad0beb4bc6fd481de09aae4ad0658e` |
| MD-028, torch 2.2.2 | `91de50bc32501a930bc60c7b5c8a644005c906d23e58724c363cbbc5c2fd5cd9` |

A second initialization on this machine produced the same Windows fingerprint. Loading the checkpoint did not change that baseline object. Parameter count remained 3,982,720. Validation stopped at this mismatch. The checkpoint was not repaired.

## Frozen d1 and EnCodec

d1 was constructed with `DialogueD1().reset_deterministic(INIT_SEED)`. It has 26,114,816 parameters. Its in-memory fingerprint before and after the load was `c10b5729daf6d389eb74d57c98ac106d97b6d45064a1d2d9cf050525e81c29a0`. No historical d1 weight fingerprint was supplied for comparison.

Git blob SHA-256, read with `git cat-file` and hashed in Python:

| File | SHA-256 |
| --- | --- |
| `microduplex/dialogue_d1.py` | `e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa` |
| `microduplex/encodec_stream.py` | `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953` |

EnCodec path from `require_frozen_encodec_checkpoint()`:

`C:\Users\USER\.cache\torch\hub\checkpoints\encodec_24khz-d7cc33bc.th`

Size 93,171,529 bytes. The size and SHA-256 check inside that function passed. The codec was not loaded, because dataset generation did not start.

## Not measured

Dataset fingerprint, split counts, `evaluate_split()` losses, token accuracy, per-term losses, and the repeated-inference logit gap were not measured. MD-028 reported final losses of 7.242163360118866 on train and 7.309709787368774 on validation. Those figures were not recomputed.

## Tests

Focused test command and result:

```
$env:PYTHONPATH = "D:\Projects\microduplex-200"
D:\Projects\microduplex-200\.venv-windows-cpu\Scripts\python.exe -m unittest tests.unit.test_md029b_checkpoint -v
```

`Ran 0 tests in 0.963s` — `FAILED (errors=1)`.

Safety tests that do not train:

```
D:\Projects\microduplex-200\.venv-windows-cpu\Scripts\python.exe -m unittest tests.unit.test_md028_synthetic.SyntheticTrainingTests.test_real_data_gate_stays_closed tests.unit.test_md028_synthetic.SyntheticTrainingTests.test_held_out_eval_does_not_step tests.unit.test_md028_synthetic.SyntheticTrainingTests.test_missing_authorization_is_denied tests.unit.test_md029a1_safety.LineEndingIntegrityTests tests.unit.test_md029a1_safety.TrainingEntryTests.test_encodec_checkpoint_contract tests.unit.test_md029a1_safety.TrainingEntryTests.test_candidate_configuration_and_parameter_count -v
```

`Ran 7 tests in 0.368s` — `OK`.

No optimizer step or backward pass ran. `scripts/md028_train.py` was not called. Training authorization was not changed.
