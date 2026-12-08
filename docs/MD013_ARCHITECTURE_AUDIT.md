# MD-013 architecture audit

Candidate C is `c_compact`, architecture version `md012-selected-1`. The implementation in `ExperimentalDialogue` matches `configs/candidate_c_training.yaml`. No width, depth, or head count was changed for this milestone.

| Piece | Value |
| --- | --- |
| Temporal layers | 4 |
| Temporal hidden | 256 |
| Temporal heads / KV heads / head dim | 4 / 2 / 64 |
| Temporal feed-forward | 768 |
| Depth layers | 2 |
| Depth hidden | 128 |
| Depth heads / KV heads / head dim | 2 / 1 / 64 |
| Depth feed-forward | 384 |
| Codebook steps | 8, sequential |
| Vocabulary | 1,024 |
| Context limit | 1,200 |
| Sample rate / frame rate / hop | 24,000 Hz / 75 Hz / 320 samples |
| Codec | `encodec_24khz_6kbps` |
| Parameters | 3,982,720 |
| Initialization seed | 20261203 |

Language ids, from the MD-010 record: Hindi 0, English 1, Hinglish 2, unspecified 3. Turn ids, in the order already used by the 4-way head: silence 0, backchannel 1, hold 2, take-floor 3. Activity is a 2-logit head. The loss score is logit 1 minus logit 0.

A synthetic batch of shape `[1, 4, 8]` produced hidden `[1, 4, 256]`, code logits `[1, 4, 8, 1024]`, activity heads `[1, 4, 2]`, and turn logits `[1, 4, 4]`. Changing teacher codebook 0 leaves codebook-0 logits unchanged and moves codebook-1 logits, which is the coarse-to-fine dependency.

The MD-010 sequence forward runs on Candidate C because the module names match d1. The temporal mask is the training form of the KV cache. Depth is teacher-forced on the previous true code. d1 is a separate class and was not overwritten.

Package, recounted from the live weight bytes plus the 93,171,529-byte EnCodec checkpoint: 109,102,409 bytes.
