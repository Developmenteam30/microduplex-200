# MD-029B.5 Windows PyTorch 2.2.2 reconstruction

This host is Windows. It is not macOS 26.5.2, and the interpreter is Python 3.12.10, not Python 3.12.13.

Verdict: `CANONICAL_EXPORT_CREATED`

No training or optimizer step occurred. Expected fingerprints were not changed.

## Host

- Windows-11-10.0.26200-SP0
- AMD64
- CPU: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD
- Default `torch.get_num_threads()` before the experiment: 6
- Restored afterward: 6
- CUDA available: False
- MKLDNN available: True, enabled: True
- MKL available: True

## Isolated environment

Interpreter used to create the venv:

`C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe` (3.12.10)

Venv:

`.venv-md029b5-torch222/`

Install commands:

```
.venv-md029b5-torch222\Scripts\python.exe -m pip install "torch==2.2.2+cpu" "torchaudio==2.2.2+cpu" "numpy==1.26.4" --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.venv-md029b5-torch222\Scripts\python.exe -m pip install "encodec==0.1.1" "einops" --no-deps
```

| Package | Installed |
| --- | --- |
| Python | 3.12.10 |
| torch | 2.2.2+cpu |
| torchaudio | 2.2.2+cpu |
| numpy | 1.26.4 |
| encodec | 0.1.1 |
| einops | 0.8.2 |

NumPy 1.26.4 is a reconstructed pin. PyTorch 2.2.2 predates the NumPy 2 ABI. einops 0.8.2 is the unpinned EnCodec dependency. The full freeze is in `md029b5_dependency_manifest.txt`.

`.venv-windows-cpu` (torch 2.11.0+cpu) was not modified.

## EnCodec checkpoint

Reused. Not modified.

- Size: 93171529
- SHA-256: `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`

## Experiment

Command:

```
$env:PYTHONPATH = "D:\Projects\microduplex-200"
.venv-md029b5-torch222\Scripts\python.exe -m unittest tests.unit.test_md029b5_torch222 -v
```

`Ran 6 tests in 15.012s` — `OK`.

Generation uses the existing `generate_dataset` path. Two independent generations at 1 thread, then two at 4 threads.

| Run | Observed threads | Fingerprint |
| --- | --- | --- |
| 1 thread, call 0 | 1 | `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af` |
| 1 thread, call 1 | 1 | `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af` |
| 4 threads, call 0 | 4 | `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af` |
| 4 threads, call 1 | 4 | `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af` |

Comparison:

- Historical `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af`: match at 1 and 4 threads
- Windows PyTorch 2.11.0 one thread: same hash, match
- Windows PyTorch 2.11.0 four threads `9f57709be22d31a2aa6b6de2f6bcf9e0b77ccf34d2eb189f0655cfc6b316edf2`: not a match

On this 2.2.2+cpu build, four threads does not reproduce the Windows 2.11.0 four-thread fingerprint. One-thread and four-thread component hashes are identical.

Counts on every run: 12 examples, 8 train, 4 validation.

Shapes and dtypes: user and companion tokens `(150, 8)` int64; user activity, companion activity, and turn int64; waveforms `(48000,)` float32.

### Per-example hashes (1 thread equals 4 threads)

| Example | Split | user_tokens | companion_tokens | user_activity | companion_activity | turn |
| --- | --- | --- | --- | --- | --- | --- |
| both_silence | train | `17937615972ebc7fa160135cc5bd47e51033fec745b72f7d161f84bfdc92fab9` | `17937615972ebc7fa160135cc5bd47e51033fec745b72f7d161f84bfdc92fab9` | `655a3ef0465a9f30fddf25f4dde0c19a05c6f9069b83961800c1944165955273` | `655a3ef0465a9f30fddf25f4dde0c19a05c6f9069b83961800c1944165955273` | `655a3ef0465a9f30fddf25f4dde0c19a05c6f9069b83961800c1944165955273` |
| user_tone | train | `074410f6aeb98efa9f01d32685defae374666bfadb504a9c460c10fef1ef4af7` | `17937615972ebc7fa160135cc5bd47e51033fec745b72f7d161f84bfdc92fab9` | `b29f00e8a4e67703038921af2188948b3afc00da5d0fb45a016c2121cd6b139a` | `655a3ef0465a9f30fddf25f4dde0c19a05c6f9069b83961800c1944165955273` | `ccbf05126185c727bbf4ce76e0853984a1e30b2952a9f32705a4006fe5745a0c` |
| companion_tone | train | `17937615972ebc7fa160135cc5bd47e51033fec745b72f7d161f84bfdc92fab9` | `074410f6aeb98efa9f01d32685defae374666bfadb504a9c460c10fef1ef4af7` | `655a3ef0465a9f30fddf25f4dde0c19a05c6f9069b83961800c1944165955273` | `b29f00e8a4e67703038921af2188948b3afc00da5d0fb45a016c2121cd6b139a` | `3159e367145d4031581de21d3e924fe802f9c2bd67e7d75a5b2f188c5886ddd4` |
| both_tone | train | `074410f6aeb98efa9f01d32685defae374666bfadb504a9c460c10fef1ef4af7` | `94c408e053d9fa949419b6b9e738ce078920d5e6725ff276c9b8468009d674ce` | `b29f00e8a4e67703038921af2188948b3afc00da5d0fb45a016c2121cd6b139a` | `b29f00e8a4e67703038921af2188948b3afc00da5d0fb45a016c2121cd6b139a` | `b29f00e8a4e67703038921af2188948b3afc00da5d0fb45a016c2121cd6b139a` |
| user_then_companion | train | `b33a67dd9a42fdaaffb4ff45222e55c2de2fddc678994b7d15a5ee8df4ce1cc9` | `143f3c99ce91cdfb1ed631df11ab0994351f0ec03cf727069e7709c715328d91` | `897d3bf80f71d89d1feff41c626c444de641dabe44943398b24f039d9238cc5f` | `cf5fa8da25cd5990d8ab1182314ff19308d28193daff67c72e3614ad1b398817` | `b5353aee1635956c7815ed1a3c6752f3535eb7f72af3df6df9f367831cd0f3fa` |
| staggered | train | `d617fd6f331b2f43bc81a238e50d8135afafe21979abaeaa5553347a488cfc26` | `bf4e957c3ef618481246f59b8f0631cf5f2e7ac0eeaabc0b8d3d5f9795f078b3` | `1564942a09b1b246e3b6776de6521a1d7e46d994991fcac692042d905941e8e4` | `76cac1d59887078344d98bed9f9539f1e0f375572b5fc3fe1236a15072269adb` | `8b2741f2887d71eb8e35af4d70322e225d0c5678c800148e8e9fa379a538e433` |
| user_middle | train | `c38d52c6cfa36b7a60f64312cc3d3c3cff683be43034f170ab8989a25cee4ece` | `17937615972ebc7fa160135cc5bd47e51033fec745b72f7d161f84bfdc92fab9` | `dbcb8cf0f080b899f09ab49046dcc309f5f84ec320963355c6b4740e4a8e12e2` | `655a3ef0465a9f30fddf25f4dde0c19a05c6f9069b83961800c1944165955273` | `73cfb6a1fa86432afb0024335722b8f4f006838991695115ec9866026c0ab1ff` |
| companion_late_user | train | `b128becf50dd4fdf887ab0512dccea771a125ca9b424a83a7f7e031d41be3e2d` | `f31b43c050ae9304d901c7cac4e405f662c561261cdb93c7e55c0f5aabc7de73` | `cf5fa8da25cd5990d8ab1182314ff19308d28193daff67c72e3614ad1b398817` | `b29f00e8a4e67703038921af2188948b3afc00da5d0fb45a016c2121cd6b139a` | `8fb357fd6fef2bdadc4cad4331f22efebe77493b4be7c45a83614aa5f2ea062d` |
| val_user_tone | validation | `94c408e053d9fa949419b6b9e738ce078920d5e6725ff276c9b8468009d674ce` | `17937615972ebc7fa160135cc5bd47e51033fec745b72f7d161f84bfdc92fab9` | `b29f00e8a4e67703038921af2188948b3afc00da5d0fb45a016c2121cd6b139a` | `655a3ef0465a9f30fddf25f4dde0c19a05c6f9069b83961800c1944165955273` | `ccbf05126185c727bbf4ce76e0853984a1e30b2952a9f32705a4006fe5745a0c` |
| val_companion_tone | validation | `17937615972ebc7fa160135cc5bd47e51033fec745b72f7d161f84bfdc92fab9` | `94c408e053d9fa949419b6b9e738ce078920d5e6725ff276c9b8468009d674ce` | `655a3ef0465a9f30fddf25f4dde0c19a05c6f9069b83961800c1944165955273` | `b29f00e8a4e67703038921af2188948b3afc00da5d0fb45a016c2121cd6b139a` | `3159e367145d4031581de21d3e924fe802f9c2bd67e7d75a5b2f188c5886ddd4` |
| val_both_tone | validation | `2a4a11a59d5665cbec3e4693c32e709efb27873b15bf131ec4412389635fa3cb` | `f8d43d48cb50b2beeac7ef204bc6259864131576e79f845e174e876f2c1efe09` | `b29f00e8a4e67703038921af2188948b3afc00da5d0fb45a016c2121cd6b139a` | `b29f00e8a4e67703038921af2188948b3afc00da5d0fb45a016c2121cd6b139a` | `b29f00e8a4e67703038921af2188948b3afc00da5d0fb45a016c2121cd6b139a` |
| val_transition | validation | `92994b94ac0007e171b70f4d0a2917bcd3df789571f99005c22631cfb8b4a9dd` | `5a9e3fd40a50d74e8333a25cf0b58587e6ccdfd4e9ed3f14d334e4fd57b50e78` | `897d3bf80f71d89d1feff41c626c444de641dabe44943398b24f039d9238cc5f` | `cf5fa8da25cd5990d8ab1182314ff19308d28193daff67c72e3614ad1b398817` | `b5353aee1635956c7815ed1a3c6752f3535eb7f72af3df6df9f367831cd0f3fa` |

### Waveform hashes

Repeated renders match. Silence waveform `ea0787f65f73b0013d03b359490e3125211b28ad5c1502ffb1544c0ded4192f5`. User 440 Hz tone `27dc6dbfd8b5cebd5b42b9112bc0a04e3489b1c9df2d2e75c4a6da63e4ae7432`. Full per-example waveform hashes are in `artifacts/md029b5/manifest.json`.

## Canonical export

`artifacts/md029b5/dataset.pt`

- Bytes: 288546
- SHA-256: `f0ffe0e4ffd478fc0aa1b709e2e19f858430141fe0d508c3f4b516275977f216`
- Fingerprint: `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af`
- Saved from threads: 4
- Matching threads: 1 and 4

`artifacts/md029b5/manifest.json` records those hashes. Reloading `dataset.pt` and calling `dataset_fingerprint` returns the historical fingerprint. The file bytes were unchanged by that read.
