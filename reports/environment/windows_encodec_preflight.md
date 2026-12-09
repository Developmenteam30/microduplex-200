# MD-029A.2 Windows EnCodec CPU preflight

Date of this run: 2026-12-09. CPU only. No training.

## Environment

| Item | Value |
| --- | --- |
| OS | Windows-11-10.0.26200-SP0 |
| Python | 3.12.10 (MSC v.1943 64 bit AMD64) |
| Interpreter | `D:\Projects\microduplex-200\.venv-windows-cpu\Scripts\python.exe` |
| torch | 2.11.0+cpu |
| torch.version.cuda | None |
| torch.cuda.is_available() | False |
| torchaudio | 2.11.1+cpu |
| encodec | 0.1.1 |
| numpy | 2.5.5 |
| psutil | 7.2.2 |

## Checkpoint

Resolved by `require_frozen_encodec_checkpoint()`:

`C:\Users\USER\.cache\torch\hub\checkpoints\encodec_24khz-d7cc33bc.th`

- Size: 93,171,529 bytes
- SHA-256: `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`

The same check passed again after encode and decode.

## Loaded model

`load_frozen_codec()` on CPU.

| Property | API | Value |
| --- | --- | --- |
| Device | every `parameter.device` | `cpu` |
| Evaluation mode | `model.training` | false |
| Sample rate | `model.sample_rate` | 24000 |
| Bandwidth | `model.bandwidth` after `set_target_bandwidth(6.0)` | 6.0 |
| Channels | `model.channels` | 1 |
| Segment | `model.segment` | None |
| Frame rate | `model.frame_rate` | 75.0 |
| Active codebooks | `quantizer.get_num_quantizers_for_bandwidth(frame_rate, bandwidth)` | 8 |
| Maximum quantizers | `quantizer.n_q` | 32 |
| Codebook bins | `quantizer.bins` | 1024 |

`quantizer.n_q` is 32 because the 24 kHz constructor sizes the quantizer for the 24 kbps target. At 6.0 kbps the active count is 8.

## Encode and decode

Synthetic mono noise, `torch.float32`, shape `(1, 1, 24000)`, finite, generator seed 20261209, amplitude 0.05. `torch.inference_mode()` on CPU.

| Measurement | Value |
| --- | --- |
| Encode | succeeded |
| Codes | `(1, 8, 75)` |
| Code range | minimum >= 0 and maximum < 1024 |
| Scale | None |
| Decode | succeeded |
| Decoded waveform | finite, shape `(1, 1, 24000)` |
| Input samples | 24000 |
| Output samples | 24000 |
| Model sample rate after decode | 24000 |
| Load | 0.3440 s |
| Encode | 0.0936 s |
| Decode | 0.0914 s |
| RSS before load | 402,173,952 bytes |
| RSS after load | 521,023,488 bytes |
| RSS after encode | 529,600,512 bytes |
| RSS after decode | 535,240,704 bytes |
| Peak RSS in this process | 535,240,704 bytes |

RSS is process resident memory from `current_rss_bytes()` (psutil). The decoded tensor does not carry its own sample-rate field.

## Tests

```
$env:PYTHONPATH = "D:\Projects\microduplex-200"
D:\Projects\microduplex-200\.venv-windows-cpu\Scripts\python.exe -m unittest tests.unit.test_md029a1_safety tests.unit.test_md029a2_encodec -v
```

Result: `Ran 23 tests in 5.185s` — `OK`.

## Limitations

- No speech-quality score.
- The frozen streaming adapter was not modified and was not called.
- `scripts/md028_train.py` was not run. No `--probe-steps`. No Candidate C optimizer step.
- Loading printed a PyTorch `FutureWarning` that `torch.nn.utils.weight_norm` is deprecated. The load still completed.
- Training and recruitment remain closed.
