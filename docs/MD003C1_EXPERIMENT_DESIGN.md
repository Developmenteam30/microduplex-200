# MD-003C1 experiment design

C3 is not frozen. The original checkpoint stays at `checkpoints/md003b3/c3/best.pt`. Every experiment writes under `checkpoints/md003c1/`. `microduplex/c3_guard.py` refuses a destination that is the original file or a path inside `md003b3`, and it checks the original SHA-256 before training.

No teacher is used. The objectives are local differentiable losses. STOI and ESTOI stay evaluation metrics. The dataset manifests, splits, and C3 parameter caps are unchanged. The test split is not used for optimization or selection. Training data is the accepted FLEURS train split. Seed is 20261202.

The diagnosis found collapsed codebooks. These runs test whether a spectral objective or language-balanced sampling moves that state. They do not reset the codebooks and they do not change the quantizer.

## Experiments

All three load the C3 weights, create a new Adam optimizer at learning rate 1e-4 and betas (0.9, 0.999), and train 400 steps of 4 frames (7680 samples). Every 100 steps the unweighted mean of Hindi and English validation objective is measured on the first 8 sorted validation clips per language. The saved checkpoint is the lowest of those scores. The final comparison uses STOI, not that score. The runs are launched one at a time.

| ID | Objective | Sampling |
| --- | --- | --- |
| C3-A | Existing waveform L1 + single-resolution log-magnitude L1 + quantizer loss | Hindi and English alternate by step |
| C3-B | Waveform L1 + multi-resolution log-magnitude L1 and spectral convergence at FFT 512, 1024, and 2048, plus the same quantizer loss | Same alternation and seed as C3-A |
| C3-C | C3-B objective | One Hindi clip and one English clip each step, averaged with equal weight |

C3-A is the baseline objective. The STOI implementation did not need a correction, so C3-A does not change the metric. It asks whether more steps of the original objective leave the collapse in place.

C3-B adds spectral convergence and two extra STFT resolutions. It does not optimize STOI directly.

C3-C uses the same objective as C3-B and removes the chance that one language occupies the whole step. The two backwards run one after the other so both graphs are not held at once.

## Smoke gate

Two steps of C3-C run first. If peak resident memory is unsafe on this 8 GB machine, the long runs stop and the requirement is reported.

## Evaluation

Each finished run is scored on accepted validation clips that are long enough for STOI (at least 24960 samples). Reported values are unscaled SNR, STOI, ESTOI, log-spectral distance, spectral convergence, and waveform L1, separately for Hindi and English. Codebook usage is counted again. The INT8 file size is the exported file size. Listening wavs are written and not scored. A recommendation that needs human listening stays blocked while the score sheet is empty. The codec is not frozen.
