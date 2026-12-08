# MD-003D2 FSQ forensic report

No training step was taken. The selected FSQ checkpoint, C3, and C3-D are unchanged.

| File | SHA-256 |
| --- | --- |
| FSQ step 300 | `7767a299b9ec5173362b25c14f5af013bab9485bda8123fdbdb818884921254d` |
| C3 | `cb18c98739d666cb61f0078800b5932740b65e87a67b084939f0bbd4d65fd497` |
| C3-D | `47fd9a5cc4a650a1f3ed66c694c59fcdb76922a0343e47f96b6f78762a70750a` |

The checkpoint is step 300, seed 20261202, experiment `fsq`. Its state dict matches the current FSQ module: 3,454,609 parameters and zero quantizer parameters. Validation audio is 24 kHz, mono, 16-bit, scaled by 1/32768. There is no companding. Every scored clip matches the decoder length. There are no NaNs or infinities. Manifest hashes are the same values recorded in MD-003B3. The script is `scripts/diagnose_fsq_forensics.py`.

## Where the signal dies

On the first Hindi validation clip the input RMS is 0.013. The encoder output has standard deviation 0.191 and peak 0.94. Quantization matches dequantization, with values inside [-0.67, 0.50]. The decoder then emits RMS 0.0047, standard deviation 0.0032, and peak 0.056.

The first English clip has input RMS 0.036. Its encoder statistics are almost the same, and the recorded decoder extrema are the same as the Hindi clip: minimum -0.01076 and maximum 0.05640. The decoder output does not follow which language entered.

Removing the rounding and passing `tanh(encoder output)` to the decoder does not restore the waveform. Validation correlation is -0.0015 for Hindi and about 0 for English, against -0.0031 and about 0 with FSQ. Adding 0.5 to channel 0, about one bin on the normalized grid, changes the output by at most 0.0014. The quantizer is not the step that removes the speech.

## Channels

Eight of sixteen channels put more than 99% of frames in the center bin, and those eight do so in every time quartile, for Hindi and for English. Their encoder absolute maximum is below 0.24. A level-5 bin keeps the center code until `tanh(z)` exceeds 0.25, which needs `|z|` above about 0.255. These channels are inactive, not saturated: they never reach the next bin. The other channels do leave the center, but the busiest of them still has perplexity 1.77. Mean center-bin occupancy is 81.7%.

## What the loss is doing

On one fixed Hindi batch and one fixed English batch, with no optimizer step:

| Component | Mean value | Encoder gradient norm |
| --- | ---: | ---: |
| Waveform L1 | 0.0052 | 0.038 |
| Log magnitude | 11.30 | 3.39 |
| Spectral convergence | 11.30 | 122.3 |

The training objective adds the waveform term to one third of the sum of the other two. The spectral-convergence gradient is about 3,000 times the waveform gradient. Log magnitude is a similar share of the scalar loss and is also blind to phase. Both encoder and decoder gradients are finite and nonzero. The decoder gradient norm from the total loss is 3776. That update direction can satisfy a magnitude spectrum while the time-domain waveform stays uncorrelated. Validation STOI remains 0.107 Hindi and 0.218 English, ESTOI stays about zero, and correlation stays about zero. RMS ratio is 0.43 Hindi and 0.94 English.

## Decision

The reconstruction failure is the encoder-decoder mapping, trained under a phase-blind spectral objective that overwhelms the waveform term. FSQ center bins are real, and they are a consequence of encoder channels that stay below the rounding threshold. They are not the cause of the zero correlation, because the same correlation remains when rounding is removed.

The smallest correction is to change the objective weights, not the network. Before any new run, a fixed validation batch should show a waveform gradient within an order of magnitude of the spectral-convergence gradient. The continuous, unrounded path on the validation set should then be checked for correlation. A one-bin latent shift should move the output by more than 0.0014, and the Hindi and English output extrema should separate. Only after that is an FSQ level change worth testing.

This codec is not intelligible, and it is not frozen. No training run was started.
