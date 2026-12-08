# MD-017 training strategy

These stages are a proposal. None of them is an approved training action. Candidate C was not trained.

The configuration hash was recomputed from the canonical shape and matches the yaml and the MD-013 record: `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220`. The yaml was not edited. MD-012 selected this shape (4 temporal layers at width 256, 2 depth layers at width 128, 8 codebooks, 3,982,720 parameters). MD-012 did not store that hash; MD-013 computed it from the same shape.

Every stage waits on the nine authorization gates. A passing loss on synthetic audio is not an exit.

| Stage | Objective | Data and labels | Loss | Metrics | Entry | Exit | Risk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A. Audio tokens | Predict all eight EnCodec codebooks | Two-channel audio. Companion waveform encoded by the frozen 24 kHz 6 kbps checkpoint. Activity labels not required yet | Eight codebook cross-entropies. MD-010 weights, not tuned | Per-book accuracy on a speaker-disjoint split. Frozen-decoder reconstruction, reported, not claimed as speech quality | Gates open and the minimum set exists | The metric is reported. A numeric pass mark is a later decision | Read speech such as FLEURS does not satisfy this exit |
| B. Activity | User and companion activity | Same audio plus activity marks. Unlabeled frames stay masked | Existing activity binary cross-entropy | Frame accuracy and timing error on labeled frames only | Stage A report exists | Same: reported, not a fixed threshold | A missing label must not become "silent" |
| C. Turn-taking | When the companion speaks or stays silent | Turn marks: silence, backchannel, hold, take-floor | Existing 4-way cross-entropy | Transition accuracy and response timing on labeled frames | Stage B report exists | Reported | The head can fire without the behavior being natural |
| D. Duplex | Simultaneous audio, overlap, interruption | Explicit overlap and interruption spans | Optional terms, weights still 0 until a reviewer sets them | Event timing on labeled spans | Stage C report exists and those spans exist | Reported | Inferring overlap from energy is not this stage |
| E. Languages | Hindi, English, Hinglish | All three languages in the split, including code-switching | Same losses, conditioned on the language id | Consistency and code-switch marks, by language | Each language is in the held-out speakers | Reported per language | An English-only split cannot exit this stage |
| F. Joint | The approved objectives together | The union of the labels the reviewer turned on | Sum of the approved weighted terms | Audio, conversational, and the 13.333 ms deadline on the target device | Stages A–E reports exist | Production criteria in the evaluation note, not this proposal | Offline loss is not full-duplex success |

Loss weights stay the MD-010 readiness defaults. Changing them is an experiment, not a default.
