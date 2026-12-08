# MD-004 codec comparison

Verified means the source, config, or a file measured in this run. Published means the project's own card or README. Unknown means it was not measured. Objective scores are from the validation window in `docs/MD004_BENCHMARK_RESULTS.md`. They are not listening scores.

| Item | EnCodec 24 kHz | DAC 24 kHz | SNAC 24 kHz | Mimi |
| --- | --- | --- | --- | --- |
| Reconstruction on this validation set | Measured. At 6 kbps, Hindi STOI 0.871 and English 0.920. At 24 kbps, 0.937 and 0.963. | Not measured. Install failed. | Measured. Hindi STOI 0.759, English 0.828. | Measured at 8 codebooks. Hindi STOI 0.766, English 0.844. |
| Causal encoder | Verified. `causal=True` and left padding in `SConv1d`. | Verified non-causal. Kernel 7 uses padding 3. | Verified non-causal. Same centered padding. | Verified. `use_causal_conv: true` and left padding. |
| Causal decoder | Verified. Same causal transposed convolution, `trim_right_ratio` 1.0. | Verified non-causal. Outer kernel 7 uses padding 3. | Verified non-causal. | Verified. Same causal flag and trim ratio 1.0. |
| Streaming support | The convolutions and LSTM are causal. Installed `encode()` has no cache. Independent 320-sample chunks differ from offline by max abs 0.070. Not passed. | Not claimed by the padding. Not run. | Not claimed. Independent 512-sample chunks differ by max abs 0.123. | Causal convolutions. Transformers 4.46 has no convolution cache. Independent 1,920-sample chunks differ by max abs 0.041. Not passed. |
| Algorithmic latency | One hop is 320 samples, 13.33 ms. The full receptive field was not counted. | Unknown. | Unknown. Right padding means the encoder reads future samples. | One hop is 1,920 samples, 80 ms, matching the Kyutai frame figure. Attention `sliding_window` is 250 frames. |
| Official checkpoint | 93,171,529 bytes, the torch hub file that was loaded. | 299,001,381 bytes, GitHub release 0.0.4. Not downloaded. | 79,488,254 bytes. | 384,649,828 bytes. |
| Quantized file | No official int8 file was found. A local per-tensor int8 copy is 23,421,542 bytes and was not decoded. | Unknown. | No official int8 file. A local copy is 20,003,822 bytes and was not decoded. | No int8 file in the Mimi tree. A local copy of the loaded floats is 96,359,994 bytes and was not decoded. |
| Bitrate | 6 and 24 kbps were both scored. Codebooks of 1,024. | Published 8 kbps for this release. | Published 0.98 kbps. Three codebooks of 4,096. | Scored at 8 codebooks, 1.1 kbps. The loaded config object says 32 because the JSON omits the field. |
| Sample rate | 24 kHz mono. | 24 kHz release. | 24 kHz mono. | 24 kHz mono. |
| Frame rate | 75 Hz. | Not loaded. | Encoder hop 46.875 Hz, then strides 4, 2, and 1. | 12.5 Hz. |
| Mobile CPU | Unknown. Desktop RTF was 0.16 at 6 kbps. | Unknown. Not run. | Unknown. Desktop RTF was about 0.50 to 0.57. | Unknown. Desktop RTF was about 0.22. |
| Licence | Code: MIT. Checkpoint fetched by that repository. HF card licence field: absent. | README: MIT for code and weights. | Code and card: MIT. | Weights: CC-BY-4.0. |
| Commercial suitability | MIT allows commercial use of the code. Training-data terms were not reviewed. | MIT, if the README statement is the weight grant. Not re-read from inside the weight file. | MIT. | CC-BY-4.0 allows commercial use with attribution. |
| Whole package under 200 MB | The codec file alone is under 200 MB. A dialogue model still has to fit in the remainder. | The codec file alone is over 200 MB. | The codec file alone is under 200 MB. | The official codec file alone is over 200 MB. |

Android and iOS exports were not built. Hinglish was not in the validation audio.
