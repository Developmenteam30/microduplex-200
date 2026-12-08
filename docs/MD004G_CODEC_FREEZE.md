# MD-004G codec freeze

Status: `SELECTED_AND_FROZEN_FOR_CONTINUED_DEVELOPMENT`

EnCodec 24 kHz at 6 kbps is the codec for continued MicroDuplex-200 development. The freeze covers codec selection and checkpoint identity. It does not mean the production-readiness gates are complete.

No dialogue training was run. The checkpoint and the streaming adapter were not edited. No other codec was added.

## Frozen assets

Both hashes were checked before and after reading the installed model. Both matched.

| Asset | Identity | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| Checkpoint | `encodec_24khz-d7cc33bc.th` | 93,171,529 | `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf` |
| Adapter | `microduplex/encodec_stream.py` | unchanged | `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953` |

The checkpoint path checked is `/Users/raghunathsingh/.cache/torch/hub/checkpoints/encodec_24khz-d7cc33bc.th`. The loaded model name is `encodec_24khz` from `encodec` 0.1.1.

## Audio format and token interface

Read from the loaded model after `set_target_bandwidth(6.0)`.

| Item | Value |
| --- | --- |
| Sample rate | 24,000 Hz |
| Channels | 1 |
| Waveform normalization | off |
| Segment split | none (`segment` is `None`) |
| Encoder hop | 320 samples (ratios 2, 4, 5, 8) |
| Frame rate | 75 Hz |
| Frame duration | 13.333 ms |
| Latent dimension | 128 |
| Codebook size | 1,024 (10 bits) |
| Codebooks built | 32, the 24 kbps maximum |
| Codebooks used at 6 kbps | 8 |
| Bandwidth per codebook | 0.75 kbps at the 75 Hz frame rate |
| Tokens | 600 per second |
| Code layout | `encode` returns `[batch, 8, frames]`, each entry an index in `0..1023` |

`quantizer.encode` is called with the frame rate and the selected bandwidth. Eight is `floor(6 / 0.75)`. The separate language-model checkpoint named in `get_lm_model` was not loaded and is not part of this freeze.

## Neural budget

| Item | Bytes |
| --- | ---: |
| Strict neural package limit | 200,000,000 |
| Frozen checkpoint | 93,171,529 |
| Remaining neural budget | 106,828,471 |

Runtime dependencies are outside this budget. That includes the installed `torch`, `numpy`, `torchaudio`, and `encodec` code. Those bytes are not subtracted from the 106,828,471-byte remainder.

## What this freeze does not close

Final-tail handling has not passed. `flush` still does not return a partial hop. Human intelligibility has not passed: no listener scores. Mobile performance has not been measured. Full-duplex operation, Hinglish support, and production readiness have not passed. MD-004 through MD-004E stay as written. The failed C1, C2, C3, and FSQ experiment records stay as written and are not this codec.
