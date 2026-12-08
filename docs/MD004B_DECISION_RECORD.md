# MD-004B decision record

EnCodec 24 kHz at 6 kbps is not selected and not frozen.

The package can keep state. `encodec` 0.1.1 does not expose it: `SLSTM` drops `(h, c)`, and there is no streaming method. The convolutions are causal. A separate adapter carries convolution context and LSTM state and, on 312 validation clips, matches the offline waveform at correlation 0.999996 or higher, with equal length and no leftover samples. The worst single sample is 0.063. That is a sparse gap, not the independent-hop mismatch from MD-004.

The first sample still needs 2,240 samples of input (93.33 ms) because the final encoder convolution's reflect pad reads six future latent frames. After that fill, further future samples are not required. A trailing fragment shorter than one 320-sample hop was not reproduced: filling it with zeros moved the tail by 0.37. These validation clips ended on a hop, so that case did not arise.

Streaming STOI is 0.871 Hindi and 0.920 English, the same as the offline run. No listener scores exist. Eight prepared pairs are not the MD-003 listening test. STOI is not naturalness.

The checkpoint is 93,171,529 bytes, inside the 200,000,000-byte neural limit, leaving 106,828,471 bytes. Desktop offline RTF is 0.20. Streaming RTF is 1.81 at 20 ms chunks and 0.30 at 320 ms chunks, on this CPU only. Process RSS peaked at 969,388,032 bytes. That does not establish a phone build. The int8 file was not decoded.

| Gate | Result |
| --- | --- |
| Stateful streaming shown, or a hard architectural block recorded | Shown, with a 93.33 ms initial lookahead and an unmatched sub-hop tail |
| Streaming quality measured | Measured. Same STOI as offline |
| Human listening completed | Not done. Scores are blank |
| Package size checked | 93,171,529 bytes. Remainder 106,828,471 |
| Runtime assessed | Desktop CPU only. Not a phone result |

No training was run. Protected checkpoints and the MD-004 reports were not modified. This result does not make the system full-duplex, and it does not choose the dialogue architecture.
