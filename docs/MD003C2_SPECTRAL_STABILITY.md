# MD-003C2 spectral stability

The C3-B and C3-C objective divided the full spectrogram error by `max(||S||, 1e-5)`. On a quiet opening `||S||` is near that floor while `||S − Ŝ||` is not, and the Hindi selection score reached 6.3×10^7. The loss was not capped. The denominator was the problem.

The stabilized term is `stable_spectral_convergence` in `microduplex/codec/objectives.py`.

A reference STFT frame is near-silent when the sum of its squared magnitudes is below `1e-4`. Those frames are removed from both the numerator and the denominator. Frames at or above the threshold keep their full error. If a resolution has no active frames, that spectral-convergence term is zero.

After silent frames are removed, the denominator is `max(||S_active||, 1e-2)`. The epsilon is only a floor under a norm that has already had silence removed. The returned loss is not clipped.

Waveform L1, log-magnitude L1, and the quantizer loss are the same terms as the earlier spectral objective. Each training step logs the waveform term, the log-magnitude term, the spectral-convergence term, and the silent and active frame counts.

`tests/unit/test_c3d_recovery.py` checks a silent input, a near-silent input, a normal tone, a very low-amplitude tone, and a mixed batch. Each case requires a finite loss, a finite spectral-convergence term below 100, and a finite gradient. The silent case with a loud prediction has zero active frames and a spectral-convergence term of zero.
