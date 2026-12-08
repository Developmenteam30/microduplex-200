# MD-017 evaluation criteria

Research targets mean the number is reported on a speaker-disjoint split. Production acceptance means a separate bar. Offline evaluation does not establish full-duplex behavior.

| Test | Research | Production |
| --- | --- | --- |
| Eight-codebook token prediction | Per-book accuracy reported | A reviewer sets the accuracy bar after Stage A. None is set here |
| Reconstruction | Frozen decoder audio is saved and described | Listening protocol from the evaluation plan, not a loss value |
| Hindi, English, Hinglish | Scores reported separately, including code-switching | Same listeners, separate blocks. Hinglish is not filled by the other two |
| Turn-taking, interruption, overlap, backchannel | Timing error on labeled spans only | The same, plus a session that is not a short clip |
| Full-duplex continuity | Not claimed from a file | A live two-way session on device, without a growing queue |
| 13.333 ms frame deadline | The MD-012 Mac p99 is a reference, not a waiver | p99 at or under 13.333 ms on the target phone, codec included |
| Mobile memory, battery, heat | Unmeasured | Measured on a mid-range Android device and an iPhone |
| Package | Recount is 109,102,409 bytes | Stays strictly under 200,000,000 bytes |

A metric computed on synthetic fixtures is a pipeline test. It is not a research result and not a production result.
