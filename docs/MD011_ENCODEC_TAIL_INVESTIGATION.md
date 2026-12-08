# MD-011 EnCodec tail investigation

The adapter file was not edited. A second loaded EnCodec instance produced the offline encode and decode. The streaming session is the existing adapter.

When the input length is a whole number of hops after the 2240-sample prime, the streaming waveform matches the offline waveform. At 2240 samples the max absolute error is 0. At 2560 samples it is 8.6e-8.

When samples remain after the last full hop, the stream keeps them pending and the offline decode is longer by one hop:

| Input samples | Offline length | Stream length | Pending |
| ---: | ---: | ---: | ---: |
| 2240 | 2240 | 2240 | 0 |
| 2560 | 2560 | 2560 | 0 |
| 2561 | 2880 | 2560 | 1 |
| 2340 | 2560 | 2240 | 100 |
| 5000 | 5120 | 4800 | 200 |

The emitted prefix still matches the offline prefix within 1.8e-7 max absolute error. The missing piece is the final hop, which the offline model emits by consuming a short remainder inside its own padding.

Appending zeros to finish that hop was measured on a 2340-sample body plus 220 zeros. The lengths then match at 2560, and the waveforms do not. Max absolute error is 0.0408 and RMS error is 0.00647. Zero-fill is a different signal.

No separate finalizer was promoted into the adapter. A correct tail needs the real remainder samples. Until those samples arrive, the pending buffer is the verified behavior, and it stays bounded by one hop of 320 samples.
