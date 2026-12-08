# MD-020 speech generation experiment

The generation interface is the untrained forward: eight codebook logits, argmax ids, and a repetition share. Temperature sampling was not added. Stopping conditions for speech were not added, because there is no trained token distribution to stop.

Reconstruction through the frozen decoder was not scored. Intelligibility was not scored. Silence, artifacts, and codebook use of a trained model are `NOT_TESTED`.

FLEURS stayed on disk and was not read for this experiment. Its licence is still not accepted for training, and read speech would not answer a conversation question even if it were.

No weights were fabricated and no optimizer step ran.
