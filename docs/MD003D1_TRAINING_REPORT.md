# MD-003D1 training report

The FSQ run is not an intelligible codec. It is not frozen. C3 and C3-D were not modified.

| Checkpoint | SHA-256 |
| --- | --- |
| C3 | `cb18c98739d666cb61f0078800b5932740b65e87a67b084939f0bbd4d65fd497` |
| C3-D | `47fd9a5cc4a650a1f3ed66c694c59fcdb76922a0343e47f96b6f78762a70750a` |
| FSQ, selected step 300 | `7767a299b9ec5173362b25c14f5af013bab9485bda8123fdbdb818884921254d` |

The smoke test ran two steps. Loss and gradients were finite, the latent magnitude stayed below 0.17, quantization matched dequantization, and streaming differed from offline by 1.9e-7. Peak RSS was 479 MB. The 500-step run then used seed 20261202, batch size 1, 16 frames (7680 samples), and Adam at 1e-4. It ran on this desktop CPU for 105 seconds and peaked at 644 MB. The test split was not used. The saved checkpoint is the lowest validation objective, at step 300. Training was not extended.

Spectral convergence on the logged steps stayed between 3 and 27 after the first selection, with zero silent frames. The quantization term is zero because FSQ has no codebook loss. Hindi and English selection losses moved together: 42.2 and 31.7 at step 100, 11.1 and 9.3 at the selected step.

## Validation

| | Hindi | English |
| --- | ---: | ---: |
| Loss (waveform L1) | 0.0252 | 0.0327 |
| SNR | −0.81 dB | −1.60 dB |
| STOI | 0.107 | 0.218 |
| ESTOI | −0.010 | 0.001 |
| Correlation | −0.003 | about 0 |
| Waveform L1 | 0.0252 | 0.0327 |
| Spectral convergence | 1.18 | 1.71 |

Correlation near zero and ESTOI near zero mean the reconstructions are not understandable speech. Listening files are listed in `reports/md003d1_listening_manifest.csv`. The score column is empty.

## Latent use

Eight of the sixteen channels use only the center bin. The others use two to five levels, but the center bin still holds most of the tokens. The best perplexity is 1.77. Mean fraction of levels used is 0.345. The grid is not collapsed to a single learned vector, and it is not being used as a spread of speech codes.

## Package and latency

The INT8 weights are 3,506,278 bytes and the quantization config is 611 bytes. The package is 3,506,889 bytes, under the 200 MB limit. Encoding 1.28 seconds took 0.068 seconds and decoding took 0.133 seconds on this desktop CPU. Offline and streaming outputs differ by at most 0.0085. These are not phone measurements and they are not a full-duplex result.

## What this run shows

Training is stable and the package is small. The scalar bins stay on their center values, and the waveform does not follow the reference. No further architecture was started.
