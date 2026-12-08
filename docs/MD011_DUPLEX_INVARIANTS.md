# MD-011 duplex invariants

These checks use the existing pipeline and the untrained initializer. They show that the control path still has the duplex tensors. They do not show barge-in quality, backchannels, or turn-taking.

| Check | Result |
| --- | --- |
| User frames advance the shared cache | 11 frames on the first clip |
| Companion audio is queued from those frames | yes |
| Both streams are present in the step | yes |
| Silence still produces frames | 3 frames |
| Interrupt drops queued companion samples | 2560 samples |
| Interrupt leaves the cache frame count | 14 before and 14 after |
| Frame index is unchanged by the interrupt | yes |
| More user audio runs after the interrupt | 2 frames, then another interrupt, then 1 frame |
| Companion codes | shape `[1, 8]`, values inside 0..1023 |
| User activity, companion activity, turn head | `[1, 2]`, `[1, 2]`, `[1, 4]` |
| Semantic backchannel | false |
| Semantic turn-taking | false |

A partial hop left 100 samples pending after the exercise. The candidates keep the same eight-codebook step and the same two-stream embedding sum. Cache tests on candidate C fill to the cap of 4 and then stay at 4, and two seeds produce identical codes.

A random initialization cannot demonstrate a meaningful interruption. The structural test only shows that dropping the playback buffer does not wipe the cache that holds the user stream.
