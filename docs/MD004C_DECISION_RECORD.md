# MD-004C decision record

EnCodec 24 kHz at 6 kbps is not selected and not frozen.

The selection gate is blocked.

| Gate | Result |
| --- | --- |
| Human listening, Hindi and English | Blocked. Listener count 0. Score sheet is empty |
| Chunk latency | Measured on this desktop only. Smallest real-time chunk is 40 ms. 20 ms RTF is 1.56–1.65 |
| Runtime optimization without retraining | Threads and mkldnn tried. Quantized inference did not run. Baseline kept |
| Physical Android or iOS | Blocked. Both NOT TESTED |
| Package under 200 MB | Checkpoint 93,171,529 bytes. Remainder 106,828,471. Not a reason to freeze |
| Stability | Sessions stay isolated. A 200-sample tail is still not emitted |

Stability, one 30 s session on the unchanged adapter: length matched, head correlation with offline was 1.000, no non-finite samples. Silence stayed finite (max abs 0.0011). Speech followed by silence matched offline. Reset, a new session after an abandoned one, and two interleaved sessions matched offline. RSS rose by 1,921,024 bytes over those 30 seconds. A 5,000-sample input emitted 4,800 samples and left 200 pending. Filling that fragment is still the MD-004B limit, not a new leak.

No training was run. The adapter file hash was unchanged. Protected checkpoints and the MD-004 and MD-004B reports were not modified. Codec tests do not establish Hinglish or full-duplex behaviour. The dialogue model was not trained.
