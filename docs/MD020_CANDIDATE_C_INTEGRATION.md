# MD-020 Candidate C integration

`UntrainedCandidate` builds `c_compact`, resets it with the existing initialization seed, and checks the configuration hash `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220`. Parameter count is 3,982,720. The forward uses `sequence_forward` on synthetic token ids. There is no backward pass and no optimizer step. Nothing is written as a trained checkpoint.

The status script times that forward at 150, 600, and 1200 frames on CPU with 4 threads, five repeats each. The p50 for the whole sequence, not for one frame, was 15.9 ms, 45.3 ms, and 105.9 ms. Five repeats are too few for a stable p99. Those times do not include EnCodec encode or decode, so they are not the 13.333 ms complete-frame result. That complete-frame measurement remains the MD-012 report. MPS was not rerun.

Argmax over the logits is recorded only as a distribution of untrained ids. It is not speech.
