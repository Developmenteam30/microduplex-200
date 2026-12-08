# MD-018 experiment selection

No experiment was selected for execution. Candidate C was not stepped. The shape is unchanged: 3,982,720 parameters, package 109,102,409 bytes, 90,897,591 bytes left under 200,000,000. Configuration hash `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220`. Frozen d1, EnCodec, and the adapter hashes match the recorded values.

Hyperparameters, if a later authorization names a run, stay the MD-017 proposals: AdamW, learning rate 1e-4, constant schedule, batch 1, accumulation 1, weight decay 0.01, clip 1.0. None of those is a tuned result. Epoch count stays unset. Loss weights stay the MD-010 readiness defaults.

Compute is the MD-017 extrapolation, not a new measurement. One batch-1 backward at context 1200 was 0.149 s forward and 0.248 s backward on CPU. That is about 89.4 seconds of graph time per audio hour, before an optimizer step, a dataloader, or EnCodec encoding. MPS was slower. Across the 14.900 hours of local FLEURS that would be about 22 minutes of CPU graph time per pass if the single cell scaled. This M1 is not claimed able to finish production training. No GPU was started. A GPU with at least 16 GB remains the unmeasured planning assumption for a batch above 1.

| Experiment | Eligible now | Objective and loss | Exit, if it is ever authorized |
| --- | --- | --- | --- |
| A. Audio tokens | No. FLEURS is `LICENCE_REVIEW_REQUIRED` and dataset acceptance is off | Eight codebook cross-entropies on frozen EnCodec ids from approved audio only | Per-book accuracy and a frozen-decoder reconstruction report. Not a duplex result |
| B. Speech generation | No. No accepted generation set | Same code loss, judged by listening, separately for Hindi and English. Hinglish audio is absent | A listening report on approved audio. Not evidence of turn-taking |
| C. Conversational duplex | No. Two-channel hours are 0 | Activity, turn, and, only if a reviewer sets the weights, overlap, interruption, and backchannel | Labeled-span timing. Offline loss is not a live duplex claim |

Entry for every row is the same: the nine gates passed on stored evidence, a written authorization that names the experiment, and a dataset whose licence and labels match that experiment. A result on A or B does not enter C.
