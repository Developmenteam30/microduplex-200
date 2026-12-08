# MD-003D3 objective correction

The step-300 FSQ checkpoint is unchanged. Its SHA-256 is `7767a299b9ec5173362b25c14f5af013bab9485bda8123fdbdb818884921254d`. C3 and C3-D are unchanged. Training, when it ran, loaded those weights into a new Adam state and wrote only under `checkpoints/md003d3/fsq/`.

The measured path for the new objective is `decoder(tanh(encoder output))`. Rounding is not in that path. Coefficients come from encoder gradient norms on eight fixed training clips: the first four sorted Hindi training files and the first four sorted English training files, each trimmed to the first 16 hops (7680 samples). No optimizer step was applied during the measurement.

## Baseline

Validation, up to 64 frames, length mismatches 0. Quantized scores match the MD-003D1 checkpoint. Continuous scores remove the rounding.

| Path | Language | Correlation | STOI | ESTOI | SNR dB | Waveform L1 | Spectral convergence | RMS ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quantized | Hindi | -0.0031 | 0.107 | -0.0096 | -0.81 | 0.0252 | 1.18 | 0.427 |
| Quantized | English | -0.0000 | 0.218 | 0.0009 | -1.60 | 0.0327 | 1.71 | 0.942 |
| Continuous | Hindi | -0.0015 | 0.085 | -0.0028 | -0.59 | 0.0245 | 1.09 | 0.308 |
| Continuous | English | 0.0000 | 0.181 | 0.0055 | -1.31 | 0.0318 | 1.31 | 0.682 |

STOI clips: Hindi 194/204, English 99/108. On the first validation clip of each language the continuous outputs share the same maximum, 0.05639, and their correlation with each other is 0.9994. Their correlations with the references are about zero. Hindi reference RMS is 0.0130 and English is 0.0364. Both outputs have RMS about 0.0034.

## Coefficients

On the continuous path the raw component means were:

| Component | Loss value | Encoder gradient norm | Decoder gradient norm |
| --- | ---: | ---: | ---: |
| Waveform L1 | 0.00472 | 0.0345 | 2.64 |
| Log magnitude | 9.47 | 9.86 | 22.8 |
| Spectral convergence | 39.45 | 312.0 | 26650 |

The MD-003D1 total uses the waveform term plus one third of each spectral term. Under that mix the effective encoder norms are 0.0345, 3.29, and 104. The waveform and spectral-convergence encoder gradients have cosine 0.992. They add. The combined-over-separate encoder norm ratio after weighting is 1.000.

The weight for a component is the geometric mean of the three encoder norms divided by that component's norm. The geometric mean is 4.735. Loss values were not used. A multiplier that would lift the waveform norm all the way to the raw spectral-convergence norm was not used.

| Component | Weight | Weighted loss | Weighted encoder gradient | Weighted decoder gradient |
| --- | ---: | ---: | ---: | ---: |
| Waveform L1 | 137.194 | 0.648 | 4.735 | 363 |
| Log magnitude | 0.4803 | 4.549 | 4.735 | 11.0 |
| Spectral convergence | 0.01518 | 0.599 | 4.735 | 404 |

The schedule is constant after this measurement. All three weighted encoder norms match. The largest is 1.000 times the smallest. Gradients are finite. The log-magnitude term still has the largest weighted loss value, which is expected once coefficients are taken from gradients. The quantized path has the same pattern: waveform encoder norm 0.0338, spectral convergence 351, cosine 0.997. Coefficients were taken from the continuous path because that is the path being trained.

## Decoder

A constant was added to one raw encoder channel at a time, then `tanh` of that tensor was decoded. The largest output change at a shift of 0.5 is 0.00621, on channel 10. A shift of 1.0 moves the output by 0.0104. The fraction of pre-tanh samples with absolute value above 1.5 is 0. The output is a small waveform, and `tanh` is in its linear region.

Hidden width does not collapse early. On the Hindi clip the decoder input standard deviation is 0.115. The last residual block ends at standard deviation 0.247 and peak 0.640. The final projection then emits standard deviation 0.00288 and peak 0.0565. Its weight norm is 0.541. The input convolution weight norm is 9.24. The same projection peak appears for the English clip.

That probe is why a short training run was allowed: the output activation is not saturated. The run is recorded in `docs/MD003D3_TRAINING_REPORT.md`. It did not make the decoder follow the waveform.
