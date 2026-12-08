# MD-004D finalization results

The streaming adapter was not edited. Its SHA-256 was `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953` before and after these tests.

## Two length contracts

`EncodecModel.forward` trims the decode to the input. Official output length equals input length on every length tried (45 lengths). That held.

The adapter emits nothing until 2,240 samples. `flush` then returns only whole 320-sample hops and leaves the remainder in `pending`. It returned 0 samples on every length. For every length, emitted samples plus pending samples equalled the input. Repeated runs matched to a maximum absolute difference of 0. Where a hop was emitted, its overlap with the official waveform had correlation 1.000 and a maximum sample error near 1e-7 or smaller.

| Input | Emitted | Pending | Absent from the returned audio |
| --- | ---: | ---: | ---: |
| 1 | 0 | 1 | 1 |
| 320 (one frame) | 0 | 320 | 320 |
| 321 (one frame + 1) | 0 | 321 | 321 |
| 2,239 | 0 | 2,239 | 2,239 |
| 2,240 | 2,240 | 0 | 0 |
| 2,241 | 2,240 | 1 | 1 |
| 5,000 | 4,800 | 200 | 200 |
| 32,000 | 32,000 | 0 | 0 |
| 32,001 | 32,000 | 1 | 1 |

Inputs shorter than 2,240 samples, including one exact frame, produce no audio. The samples sit in `pending`. A caller that concatenates only what `push` and `flush` return never hears them.

## The 200-sample tail

On 5,000 samples the session emitted 4,800 and held 200. The emitted part matched the official prefix (max abs 2.7e-8). `flush` added nothing. After a 60 s stream, a further 200 samples did the same: 200 remained pending, and `flush` returned 0.

Pushing 120 zeros to complete the next hop, without changing the adapter, did not reproduce the official tail. On this clip the maximum absolute error of that tail was 0.00220.

The official tail depends on each convolution's right pad for the true total length. Streaming state does not apply that pad. Exact reconstruction of the final fragment from the streaming state was not achieved. Normal streaming was left as it is.
