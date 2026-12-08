# MD-004C latency results

Baseline adapter, unchanged. EnCodec 0.1.1, 24 kHz, 6 kbps. Desktop only: Apple M1, CPython x86_64 under Rosetta, 8 threads. 12 Hindi and 12 English validation clips, each 2.0 s, spread across the validation split. The test split was not used.

Algorithmic lookahead is fixed at 93.33 ms (2,240 samples) before the first sample. Steady-state future samples stay 0. End-to-end algorithmic delay is the audio that must arrive before the first sample, which is the lookahead rounded up to the chunk grid. Buffering delay is the chunk length. Compute time is separate.

| Chunk | First audio in | First compute | Hindi steady RTF | English steady RTF | Real-time |
| --- | ---: | ---: | ---: | ---: | --- |
| 20 ms | 100 ms | 0.045 s | 1.56 | 1.65 | no |
| 40 ms | 120 ms | 0.081 s | 0.78 | 0.77 | yes |
| 60 ms | 120 ms | 0.079 s | 0.61 | 0.61 | yes |
| 80 ms | 160 ms | 0.085 s | 0.54 | 0.53 | yes |
| 120 ms | 120 ms | 0.084 s | 0.40 | 0.40 | yes |
| 160 ms | 160 ms | 0.087 s | 0.35 | 0.34 | yes |
| 240 ms | 240 ms | 0.101 s | 0.29 | 0.29 | yes |
| 320 ms | 320 ms | 0.114 s | 0.26 | 0.25 | yes |

The smallest chunk that sustains real time on this desktop, for both languages, is 40 ms. Larger chunks have a lower RTF and are not chosen for that reason. 20 ms does not keep up. At 40 ms the algorithmic delay is still 120 ms, because three chunks are required to pass the 93.33 ms fill.

Correlation with the offline waveform is 1.000 within 1e-12 on these 24 clips. Worst sample error is about 1e-6. Boundary jump differs from offline by less than 1e-6. Every clip matched in length and finished with nothing pending. Process peak RSS during the sweep reached 912,924,672 bytes.

This is not a phone result. Android and iOS were not timed.
