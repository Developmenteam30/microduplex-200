# MD-013 Candidate C readiness

Verdict: `TRAINING_BLOCKED`.

Candidate C matches the shape MD-012 selected. The joint loss accepts its tensors, a backward pass changes 0 weights, and a random-baseline checkpoint round-trips. Training stays closed. The blocked gates are Hinglish conversation, consented recordings, a two-channel shared clock, overlap labels, interruption labels, backchannel labels, a teacher checkpoint, and the project hold.

This verdict does not authorize a training run. It does not replace frozen d1. d1 remains 26,114,816 parameters.

Configuration hash: `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220`.

The file is `configs/candidate_c_training.yaml`. Loading it does not start training.

| Check | Result |
| --- | --- |
| Parameters | 3,982,720 |
| Neural package | 109,102,409 bytes |
| Remaining under 200,000,000 | 90,897,591 bytes |
| Eight codebook logits | `[batch, time, 8, 1024]` |
| Backward weight changes | 0 |
| Optimizer steps | 0 |
| Device cells measured | 6 of 6 |
| Conversational training rows | 0 |
