# MD-003C1 C3 diagnosis

The original checkpoint `checkpoints/md003b3/c3/best.pt` was read and not written. SHA-256 `cb18c98739d666cb61f0078800b5932740b65e87a67b084939f0bbd4d65fd497`. `last.pt` SHA-256 `15a6a69dd4d0038b9da2ffb068656f5354f9ef70c4853a71515bb4121cfdcc6a`. INT8 export `reports/md003b3_c3.int8.pt` is 50,061,842 bytes, SHA-256 `2fa0ff93fbbdceee084a0d210ca56ed6cfd83792ff32d101d3e4c083ae781f76`.

This diagnosis uses the first 16 accepted validation clips per language, 4 frames (7680 samples, 0.32 s). It is in `reports/md003c1_diagnosis.json`. The longer-window STOI numbers below are the MD-003B4 measurements of the same checkpoint.

## What was checked

STOI and ESTOI come from pystoi 0.4.1. Scores are kept only when both waveforms have at least 24000 samples at 24 kHz and pystoi emits no short-frame warning. The 0.32 s diagnosis window is too short for STOI, so it is not given a STOI score. MD-003B4 scored 1.28 s windows: Hindi STOI 0.071 (194/204 valid), ESTOI 0.008; English STOI 0.150 (99/108 valid), ESTOI 0.032.

Sample rate is 24 kHz into the encoder and 24 kHz out of the decoder. Alignment mismatches on the B4 window were 0. Median absolute lag was 88 samples for Hindi and 100 samples for English. That lag was recorded and not applied to SNR. Zero-lag correlation on the diagnosis window is already about zero, so a few milliseconds of shift does not explain the score.

Silence handling in the dataset gate was not changed. Reconstruction standard deviation is 0.00607 for both languages. The reference standard deviation is 0.0120 for Hindi and 0.0107 for English. The reconstruction is a small signal, and it does not follow the reference level per language.

## Measured codec state

| Check | Hindi | English |
| --- | --- | --- |
| Latent std | 0.01699 | 0.01700 |
| Quantized std | 0.01456722 | 0.01456722 |
| Reconstruction std | 0.006071777 | 0.006071777 |
| Correlation with reference | −0.0263 | 0.0037 |

Codebook 0 uses 1 of 1024 entries on every measured frame. Perplexity is 1.0. Dead-code fraction is 0.999. Codebooks 1–3 use 3, 4, and 3 entries. Perplexity is 2.83, 4.00, and 2.83. Dead-code fraction is above 0.996 on each. Mean frame-to-frame code change rate across the four books is 0.583; codebook 0 never changes. Codebook weight standard deviations are 0.000639, 0.000720, 0.000868, and 0.000895. Initialization is uniform on ±1/1024.

The quantized tensor has the same standard deviation for Hindi and English at the recorded precision. The reconstruction has the same standard deviation for both languages. Correlation with the reference is about zero.

## Cause

The failure that the measurements support is codebook collapse. The quantizer emits a handful of codes, codebook 0 emits one code, and the decoder output does not vary with the language or with the reference waveform. A decoder that receives an almost constant code cannot retain phonetic detail. No phoneme aligner was run. The acoustic evidence is the near-zero correlation and the language-invariant reconstruction.

The existing loss did not stop this collapse. Waveform L1 on quiet speech can fall while the waveform stays uncorrelated, and the quantizer loss is computed against codebook vectors that have barely moved. That makes the loss a condition that allowed the collapse. It is not, by itself, a separate measured defect in the STOI formula.

These were checked and are not the primary failure:

- STOI implementation. The low score matches an uncorrelated waveform. The short-window sentinel is discarded.
- Sample rate and duration. Rates match. Lengths match the hop grid.
- Temporal resolution. The hop is 80 ms, but codebook 0 does not change across frames, so the missing information is already gone at the code level.
- Encoder energy. The latent is small and similar across languages, and the quantized output is identical across languages in this sample. The identical codes are the point where the two languages become the same representation.
- Decoder capacity in isolation. The decoder is downstream of a collapsed code. Its output distribution is the same for both languages.

No teacher model was loaded. No architecture cap was changed. The participant hold remains closed.
