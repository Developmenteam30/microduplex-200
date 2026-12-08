# MD-003D3 training report

FSQ-D3 is a separate candidate. It started from the step-300 weights, seed 20261202, Adam learning rate 1e-4, betas (0.9, 0.999), batch 1, 16 frames. The training forward is `decoder(tanh(encoder output))`. Rounding was not in the loss. The objective weights are the constant coefficients in `docs/MD003D3_OBJECTIVE_CORRECTION.md`.

The step-300 file, C3, and C3-D were hashed before and after the run. All three hashes match the recorded values. Manifest hashes are unchanged. The test split was not used. No listening score was entered.

## Smoke gate

Selection uses the first 8 sorted validation clips per language, up to 64 frames, continuous path. Before any step the mean waveform L1 was 0.02561 and the mean correlation was -0.00472. The rule for continuing was a mean correlation gain of at least 0.02, or a 5% L1 drop on both languages with correlation no lower. A language whose correlation fell by more than 0.02 would also stop the run.

One hundred steps were run. Wall time for those steps was 24 seconds. Peak RSS was 671,686,656 bytes. At step 50 the logged loss was 12.64 and the batch waveform L1 was 0.0743. At step 100 the logged loss was 2.75 and the batch waveform L1 was 0.00511. Gradients stayed finite. The parameter gradient norm stayed far below the 1e4 stop.

After 100 steps the selection mean L1 was 0.02476 and the mean correlation was -0.00440. Hindi selection correlation moved from -0.0091 to -0.0006. English moved from -0.0003 to -0.0082. The gate failed, so the remaining 400 steps were not run. The saved candidate is step 100, SHA-256 `680a8279cf0f959a73b16537bc8d72e9c517d5e5662481be58032c237c856e44`.

On the same eight training batches after those steps, the weighted encoder norms were waveform 1.81, log magnitude 8.17, and spectral convergence 3.26. The largest is 4.52 times the smallest. The encoder cancellation ratio is 1.000. The combined encoder norm is 12.9 and the combined decoder norm is 55.3.

## Validation

Continuous path, same window as the baseline:

| Language | Correlation | STOI | ESTOI | SNR dB | Waveform L1 | Spectral convergence | RMS ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hindi | 0.0005 | 0.115 | 0.0041 | -0.23 | 0.0239 | 0.983 | 0.156 |
| English | -0.0017 | 0.215 | 0.0076 | -0.63 | 0.0310 | 1.012 | 0.271 |

Quantized path, measured on the same weights and not trained:

| Language | Correlation | STOI | ESTOI | SNR dB | Waveform L1 | Spectral convergence | RMS ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hindi | 0.0003 | 0.107 | 0.0043 | -0.25 | 0.0240 | 0.992 | 0.162 |
| English | -0.0015 | 0.199 | 0.0048 | -0.69 | 0.0311 | 1.046 | 0.294 |

Length mismatches are 0. STOI coverage is 194/204 Hindi and 99/108 English. SNR moved toward 0 dB while the RMS ratio fell, which is what a quieter output does when it is still uncorrelated with the reference. A latent shift of 0.5 still moves the output by at most 0.00292. The pre-tanh saturation fraction remains 0. Hindi and English output correlation on the traced clips fell from 0.9994 to 0.123, and neither output correlates with its own reference.

Mean center-bin occupancy rose from 81.7% to 91.4%. Three channels are still above 99% center. Channel 0 now reaches absolute value 9.38 and perplexity 3.87, so one channel is large while the waveform at the output is smaller. Encode of 1.28 seconds took 0.072 seconds and decode took 0.137 seconds on desktop CPU. Offline versus streaming maximum absolute difference on that clip is 0.0343. The INT8 package is 3,506,889 bytes (3,506,278 weights and 611 of config), under the 200 MB limit.

Listening files are listed in `reports/md003d3_listening_manifest.csv`. The score column is empty.

## Decision

1. Unquantized reconstruction does not work. Full-validation correlation is about zero for both languages, below the 0.15 bar used for this experiment.
2. The decoder does not respond to the latent. A half-unit shift changes the waveform by less than 0.01, before and after the 100 steps.
3. FSQ quantization has no reconstruction quality to preserve. Rounded and unrounded correlations are both about zero. Quantization was not optimized.
4. Hindi is not intelligible, and English is not intelligible. No listening scores exist.
5. The package is within 200 MB.

The codec is not frozen. The step-300 checkpoint remains the stored FSQ reference. Another training run was not started.

The objective rebalance did what it was measured to do: the three encoder gradient norms matched and stayed finite. It also left the update direction unchanged, because the waveform and spectral-convergence encoder gradients already had cosine 0.992. The amplitude is removed at the final projection. Decoder stages through the last residual block keep standard deviation near 0.25, and that projection emits standard deviation 0.0029.

The smallest next test, not run here, is a fixed-clip probe of that projection: raise its gain, or add a path from the last residual block, and require a 0.5 latent shift to move the output by more than 0.01 before any new training steps. More steps of these weights, and a change to the FSQ levels, are not supported by this run.
