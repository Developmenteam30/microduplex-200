# MD-029B.2 dataset diagnostics

Date of this run: 2026-12-10. CPU only. No training or optimizer step.

The fingerprint mismatch is in EnCodec tokens. It follows the PyTorch CPU thread count. Waveform generation and label generation do not change with that count.

The expected fingerprint was not changed.

## Environment

| Item | Value |
| --- | --- |
| OS | Windows-11-10.0.26200-SP0 |
| Machine | AMD64 |
| Processor identifier | AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD |
| Python | 3.12.10 |
| torch | 2.11.0+cpu |
| numpy | 2.5.5 |
| torchaudio | 2.11.1+cpu |
| encodec | 0.1.1 |
| Threads before and after | 6 |
| MD-028 record | MacBookAir10,1, macOS-26.5.2-x86_64-i386-64bit, Python 3.12.13, torch 2.2.2, 4 threads, NNPACK did not initialize |

## Fingerprint inputs

Hashed fields, in order: example name, split, `user_tokens`, `companion_tokens`, `user_activity`, `companion_activity`, `turn`.

The waveform is not a fingerprint field. Activity and turn labels come from integer frame bounds. Tokens come from `encode_waveform()`.

`git diff c06adcf HEAD -- microduplex/md028_experiment.py` changes the optimizer guard only.

## Threads

| Requested | Observed | Fingerprint |
| --- | --- | --- |
| 1, first call | 1 | `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af` |
| 1, second call | 1 | `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af` |
| 2 | 2 | `9f57709be22d31a2aa6b6de2f6bcf9e0b77ccf34d2eb189f0655cfc6b316edf2` |
| 4, first call | 4 | `9f57709be22d31a2aa6b6de2f6bcf9e0b77ccf34d2eb189f0655cfc6b316edf2` |
| 4, second call | 4 | `9f57709be22d31a2aa6b6de2f6bcf9e0b77ccf34d2eb189f0655cfc6b316edf2` |

Label component hashes match across 1, 2, and 4 threads. Two waveform renders match byte for byte.

Silence waveform, shape `(150, 8)`: repeat at 1 thread matches, and 1 thread matches 4 threads. `user_tone` waveform: repeat at 1 thread matches, repeat at 4 threads matches, and 1 thread differs from 4 threads.

Examples whose token hashes differ between 1 and 4 threads:

| Example | Changed token field |
| --- | --- |
| `user_tone` | user |
| `companion_tone` | companion |
| `both_tone` | user |
| `user_then_companion` | user |

No label field changed. These four patterns are the patterns that contain a 440 Hz region. The other eight examples kept the same token hashes.

## Four-thread component record

Every token tensor is `(150, 8)`. Minima and maxima below are token IDs. The unique count is over all eight codebooks.

| Example | User min/max/unique | User SHA-256 | Companion min/max/unique | Companion SHA-256 |
| --- | --- | --- | --- | --- |
| both_silence | 36/1011/25 | `17937615972ebc7fa160135cc5bd47e51033fec745b72f7d161f84bfdc92fab9` | 36/1011/25 | `17937615972ebc7fa160135cc5bd47e51033fec745b72f7d161f84bfdc92fab9` |
| user_tone | 10/1022/124 | `50adec095d34f766e7cc41a3d9bf45f45223c7e1a404d780895e3e099d72bc8d` | 36/1011/25 | `17937615972ebc7fa160135cc5bd47e51033fec745b72f7d161f84bfdc92fab9` |
| companion_tone | 36/1011/25 | `17937615972ebc7fa160135cc5bd47e51033fec745b72f7d161f84bfdc92fab9` | 10/1022/124 | `50adec095d34f766e7cc41a3d9bf45f45223c7e1a404d780895e3e099d72bc8d` |
| both_tone | 10/1022/124 | `50adec095d34f766e7cc41a3d9bf45f45223c7e1a404d780895e3e099d72bc8d` | 3/1022/102 | `94c408e053d9fa949419b6b9e738ce078920d5e6725ff276c9b8468009d674ce` |
| user_then_companion | 10/1022/137 | `73abd998c28651c8b08a9804a42ea5da9d74ed3b263f2276c52193cbbda2db0e` | 10/1022/101 | `143f3c99ce91cdfb1ed631df11ab0994351f0ec03cf727069e7709c715328d91` |
| staggered | 16/1022/108 | `d617fd6f331b2f43bc81a238e50d8135afafe21979abaeaa5553347a488cfc26` | 3/1019/116 | `bf4e957c3ef618481246f59b8f0631cf5f2e7ac0eeaabc0b8d3d5f9795f078b3` |
| user_middle | 11/1022/142 | `c38d52c6cfa36b7a60f64312cc3d3c3cff683be43034f170ab8989a25cee4ece` | 36/1011/25 | `17937615972ebc7fa160135cc5bd47e51033fec745b72f7d161f84bfdc92fab9` |
| companion_late_user | 36/1022/117 | `b128becf50dd4fdf887ab0512dccea771a125ca9b424a83a7f7e031d41be3e2d` | 19/1022/110 | `f31b43c050ae9304d901c7cac4e405f662c561261cdb93c7e55c0f5aabc7de73` |
| val_user_tone | 3/1022/102 | `94c408e053d9fa949419b6b9e738ce078920d5e6725ff276c9b8468009d674ce` | 36/1011/25 | `17937615972ebc7fa160135cc5bd47e51033fec745b72f7d161f84bfdc92fab9` |
| val_companion_tone | 36/1011/25 | `17937615972ebc7fa160135cc5bd47e51033fec745b72f7d161f84bfdc92fab9` | 3/1022/102 | `94c408e053d9fa949419b6b9e738ce078920d5e6725ff276c9b8468009d674ce` |
| val_both_tone | 6/1019/115 | `2a4a11a59d5665cbec3e4693c32e709efb27873b15bf131ec4412389635fa3cb` | 16/1022/96 | `f8d43d48cb50b2beeac7ef204bc6259864131576e79f845e174e876f2c1efe09` |
| val_transition | 6/1022/105 | `92994b94ac0007e171b70f4d0a2917bcd3df789571f99005c22631cfb8b4a9dd` | 36/1022/78 | `5a9e3fd40a50d74e8333a25cf0b58587e6ccdfd4e9ed3f14d334e4fd57b50e78` |

Label totals: user activity `{"0": 825, "1": 975}`, companion activity `{"0": 850, "1": 950}`, turn `{"0": 250, "1": 375, "2": 575, "3": 600}`.

## Saved original arrays

Checkpoint metadata does not contain token tensors. Its non-weight keys are `architecture`, `baseline_fingerprint`, `configuration_sha256`, `context_frames`, `dataset_fingerprint`, `format`, `language_competence`, `learning_rate`, `natural_speech`, `optimizer_steps`, `real_data`, `real_training_executed`, `seed`, `state_sha256`, and `synthetic`. The weight dictionary has 67 entries.

`reports/md028_training_results.json` stores the dataset fingerprint and label totals. It does not store token arrays. The MD-028 git tree does not contain a synthetic token file.

The original arrays cannot be loaded from a saved dataset or recovered from the fingerprint string alone. One CPU thread regenerates that fingerprint.

## Tests

```
$env:PYTHONPATH = "D:\Projects\microduplex-200"
D:\Projects\microduplex-200\.venv-windows-cpu\Scripts\python.exe -m unittest tests.unit.test_md029b2_dataset -v
```

`Ran 5 tests in 18.219s` — `OK`.
