# MD-029B.3 historical reproduction

Date of this inspection: 2026-12-10.

Historical verdict: `BLOCKED_ENVIRONMENT_UNAVAILABLE`

Windows artifact verdict: not started.

No dataset was generated. No canonical artifact was written. No training or optimizer step occurred.

## Host that was inspected

| Item | Value |
| --- | --- |
| OS | Windows-11-10.0.26200-SP0 |
| system | Windows |
| machine | AMD64 |
| processor | AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD |
| Python | 3.12.10 (MSC v.1943 64 bit AMD64) |
| torch | 2.11.0+cpu |
| torch.version.cuda | None |
| Observed CPU threads | 6 |
| mkldnn available / enabled | true / true |
| mkl available | true |
| numpy | 2.5.5 |
| torchaudio | 2.11.1+cpu |
| encodec | 0.1.1 |
| Interpreter | `D:\Projects\microduplex-200\.venv-windows-cpu\Scripts\python.exe` |

## EnCodec file on this host

`require_frozen_encodec_checkpoint()` resolved:

`C:\Users\USER\.cache\torch\hub\checkpoints\encodec_24khz-d7cc33bc.th`

Size 93,171,529 bytes. SHA-256 `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`. The file was not modified.

## Exact gaps

The recorded MD-028 environment is macOS 26.5.2, Python 3.12.13, PyTorch 2.2.2, with 4 CPU threads requested. This process is Windows 11, Python 3.12.10, and PyTorch 2.11.0+cpu. Those are different versions, so this process was not used as a substitute.

Phase 2 generation, the 1-thread comparison, and Phase 3 export did not run. `artifacts/md029b3` was not created. `reports/environment/md029b3_windows_canonical_verification.md` was not written.

```
D:\Projects\microduplex-200\.venv-windows-cpu\Scripts\python.exe -m unittest tests.unit.test_md029b3_environment -v
```

`Ran 2 tests in 0.001s` — `OK`.
