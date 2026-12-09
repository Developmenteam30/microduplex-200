# MD-029A.1 Windows CPU verification

No training run was started. `optimizer.step()` was not called on Candidate C. No checkpoint was written. This file contains no credentials or environment-variable values.

## Runtime

| Item | Value |
| --- | --- |
| Python | 3.12.10, AMD64 |
| Environment | `.venv-windows-cpu` |
| torch | 2.11.0+cpu |
| torchaudio | 2.11.1+cpu |
| numpy | 2.5.5 |
| encodec | 0.1.1 |
| einops | 0.8.2 |
| psutil | 7.2.2 |
| Backend | CPU, float32 |
| `torch.version.cuda` | None |
| `torch.cuda.is_available()` | False |
| Batch size / context | 1 / 150 |
| CPU threads in the training script | 4 |

## PyTorch and torchaudio

The CPU wheel index provides torch through 2.15.0+cpu and torchaudio only through 2.11.1+cpu. torchaudio 2.11.1 declares `torch>=2.11`. The newest pair on the same minor line is torch 2.11.0+cpu with torchaudio 2.11.1+cpu. NumPy stayed at 2.5.5.

A 1,600-sample CPU tensor passed through `torchaudio.transforms.Spectrogram(n_fft=64)`. The result shape was `(1, 33, 51)`, the device was `cpu`, and the values were finite.

## Process monitoring

`current_rss_bytes()` returns this process's resident set size in bytes, or `None` when no reading is available. `current_cpu_percent()` returns process utilization since the previous call, on the same scale as Unix `ps %cpu` (100 means one core). The first call returns `None` instead of a fake zero. On this machine the Windows reading uses psutil and does not spawn `ps`.

## EnCodec checkpoint

Status: `ENCODEC_CHECKPOINT_MISSING`

Expected path: `%USERPROFILE%\.cache\torch\hub\checkpoints\encodec_24khz-d7cc33bc.th`

Expected size: 93,171,529 bytes

Expected SHA-256: `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`

The file was not downloaded. Load, sample rate, codebook count, and encode/decode were not run.

## Candidate C

Configuration SHA-256 `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220` matched. An untrained in-memory model reported 3,982,720 parameters and accepted `set_max_context(150)`. No optimizer step was applied to it.

## Consent hash

The hash is the document with newlines folded to LF. The committed consent template blob is LF and its SHA-256 is `9cfaed1f03f1ceeccdbd96cb3fa7fc015753eda66b06813b38f3be779f94e581`. The Windows working tree is CRLF. The normalized hash matches the stored constant. Training and recruitment remain closed.

## Tests

24 tests ran, 0 failed. See `docs/milestones/MD-029A1.md` for the command and the tests that were not executed.
