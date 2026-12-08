# MD-010 joint training readiness

Verdict: `TRAINING_BLOCKED`.

The loss, manifest checks, and checkpoint format run, and a backward pass leaves the weights unchanged. Training stays closed because these gates are BLOCKED: hinglish_conversational, consented_recordings, two_channel_shared_clock, overlap_labels, interruption_labels, backchannel_labels, teacher_checkpoint, project_hold. Forward and backward were measured on 6 of 6 device/length cells. This verdict does not authorize a training run.

No optimizer step ran. No weight was updated. No teacher and no dataset were downloaded. The frozen EnCodec checkpoint, the adapter, and `dialogue_d1.py` were not edited.

## Gates

| Gate | State |
| --- | --- |
| Frozen d1 parameters | 26114816 |
| Frozen hashes | True |
| Neural package bytes | 93171529 of 200000000 |
| Sequence forward matches the cached step | True (max abs 1.490e-08) |
| Backward leaves weights unchanged | True |
| Checkpoint round-trip, trained flag false | True |
| Mimi ids refused as EnCodec targets | True |
| fleurs_hindi_read_speech | PARTIAL |
| fleurs_english_read_speech | PARTIAL |
| hinglish_conversational | BLOCKED |
| consented_recordings | BLOCKED |
| two_channel_shared_clock | BLOCKED |
| overlap_labels | BLOCKED |
| interruption_labels | BLOCKED |
| backchannel_labels | BLOCKED |
| teacher_checkpoint | BLOCKED |
| project_hold | BLOCKED |

Language ids are Hindi 0, English 1, Hinglish 2, unspecified 3. Turn ids are silence 0, backchannel 1, hold 2, take-floor 3. A training sequence is `[batch, time, 8]` EnCodec ids. The companion tensor at time t is the previous companion frame. Depth is teacher-forced on the true previous codebook. The temporal mask is the training form of the KV cache.

Generated 2026-12-07T11:36:25+05:30.
