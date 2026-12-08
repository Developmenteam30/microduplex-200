# MD-013 training approval gates

`TRAINING_BLOCKED` is the data and governance result. The implementation checks below passed and still do not open training.

| Gate | State |
| --- | --- |
| Candidate C shape locked to MD-012 | Passed. Hash `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220` |
| d1 left unchanged | Passed. 26,114,816 parameters, dialogue hash unchanged |
| EnCodec checkpoint and adapter | Passed. Hashes unchanged, 93,171,529 bytes |
| Package under 200,000,000 bytes | Passed. 109,102,409 bytes |
| Eight codebook targets in the loss | Passed |
| Empty masks stay unlabeled | Passed |
| Backward changes 0 weights | Passed |
| Baseline checkpoint round-trip | Passed. Trained claims refused |
| Distillation | Disabled. Weight 0. No teacher file |
| Hindi and English read speech | Partial. 53,640.953 usable seconds. Not duplex |
| Hinglish, two-channel conversation, overlap, interruption, backchannel | Blocked |
| Consent and recruitment | Blocked. Draft `md003a2-draft-1` is unapproved. Recruitment has not started |
| Project hold | `PROJECT_HOLD` |
| Full epoch on this Mac | Unmeasured. One batch-1 backward fits |

A later approval has to arrive as its own decision, with the hold lifted, real conversational recordings, and a teacher plan that still encodes targets through the frozen EnCodec checkpoint. Selecting Candidate C is not that approval.
