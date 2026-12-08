# MD-004B streaming results

EnCodec 0.1.1, 24 kHz, 6 kbps. Validation only: 204 Hindi and 108 English clips, each the first 48,000 samples (2.0 s). The test split was not read. No training.

The adapter kept convolution and LSTM state across chunks. Offline and streaming used the same loaded weights. Every clip came back at 48,000 samples. No session finished with a pending fragment. `streaming_matches_offline` in the JSON is false because the gate was a worst sample under 1e-4, and one sample reaches 0.063.

## Stream against the offline forward

Mean correlation with the offline waveform is at least 0.999996 on every chunk size and both languages. Mean SNR of that difference is 118 dB to 124 dB. Mean RMS of the difference is between 8e-8 and 2e-5.

| Chunk | Hindi corr. | English corr. | Hindi worst sample | English worst sample |
| --- | ---: | ---: | ---: | ---: |
| 20 ms | 0.9999964 | 1.0000000 | 0.0455 | 6.2e-5 |
| 40 ms | 0.9999989 | 1.0000000 | 0.0455 | 8.0e-4 |
| 80 ms | 0.9999999 | 0.9999972 | 0.0025 | 0.0635 |
| 160 ms | 0.9999989 | 0.9999972 | 0.0455 | 0.0635 |
| 320 ms | 0.9999989 | 0.9999972 | 0.0455 | 0.0635 |

The large figure is the worst sample in that language, not the typical sample. Boundary error against offline stays near 1e-4 or smaller. The waveform's own jump at those boundaries matches the offline jump (about 0.01 to 0.05). Chunk edges are not extra clicks.

## Speech metrics of the streamed audio

STOI was valid on all 312 clips. These numbers match the MD-004 offline 6 kbps run. They are not a listening score.

| Chunk | Hindi STOI | Hindi ESTOI | Hindi SNR | English STOI | English ESTOI | English SNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 ms | 0.8706 | 0.7897 | 9.438 | 0.9202 | 0.8544 | 8.739 |
| 40 ms | 0.8706 | 0.7897 | 9.438 | 0.9202 | 0.8544 | 8.739 |
| 80 ms | 0.8706 | 0.7898 | 9.438 | 0.9202 | 0.8544 | 8.739 |
| 160 ms | 0.8706 | 0.7897 | 9.438 | 0.9202 | 0.8544 | 8.739 |
| 320 ms | 0.8706 | 0.7897 | 9.438 | 0.9202 | 0.8544 | 8.739 |

Correlation with the original is 0.934 (Hindi) and 0.916 (English).

## Latency, kept separate

Algorithmic lookahead is 2,240 samples, 93.33 ms, once, before the first sample. After that, future samples required are 0. Buffering delay is the chunk length. A partial hop under 13.33 ms can also sit in the buffer; these clips ended on a hop, so nothing was left.

| Chunk | Audio fed before first sample | Compute until that sample | Codec RTF, Hindi | Codec RTF, English |
| --- | ---: | ---: | ---: | ---: |
| 20 ms | 100 ms | 0.054 s | 1.81 | 1.80 |
| 40 ms | 120 ms | 0.093 s | 0.84 | 0.86 |
| 80 ms | 160 ms | 0.099 s | 0.57 | 0.58 |
| 160 ms | 160 ms | 0.102 s | 0.39 | 0.39 |
| 320 ms | 320 ms | 0.129 s | 0.30 | 0.30 |

The 20 ms and 40 ms rows wait past 93.33 ms because the chunk grid has to cross that fill: 4 × 20 ms is 80 ms, which is still short, so the fifth chunk (100 ms) is the first that can emit. Codec RTF is push time divided by audio duration on this desktop CPU. At 20 ms the call overhead is slower than real time. At 80 ms and above the same model is faster than real time. This is not a phone measurement.

Total audio reconstructed: 624.0 s. Output duration equals input duration on every clip.

## Listening

Scores were not collected. The manifest columns for intelligibility, content, prosody, speaker, and listener score are empty.

Material prepared, not rated: two Hindi and two English validation clips, at 20 ms and at 80 ms, each as a source file and a streamed reconstruction. That is 8 pairs, 16 files, under `reports/md004b/listening/`. The protocol is the MD-003 scale: intelligibility, content, prosody, and speaker, from listeners who use the language being judged, at least 20 listeners and at least 30 pairs per language before a language can pass. This set does not meet that bar. STOI is not a substitute.
