# MD-016 authorization gate

`evaluate` reads the hold file, the stored consent record, and the MD-013 and MD-014 verdicts. It does not read environment variables, command-line flags, or a test fixture as evidence. A unit test sets `MD016_AUTHORIZE_TRAINING=1` and the decision is still `DENY`.

| Gate | Passed | Why |
| --- | --- | --- |
| G1 Revised consent approved | No | Stored consent is `md003a2-draft-1`, `approved` is false |
| G2 Data-use rights verified | No | MD-014 accepted no corpus |
| G3 Project hold lifted | No | `PROJECT_HOLD` is still in the hold file |
| G4 Collection or download authorized | No | Recruitment and acceptance stay disabled |
| G5 Provenance verified | No | Conversational two-channel seconds are 0 |
| G6 Annotations verified | No | No approved annotation set |
| G7 Teacher ready | No | No teacher checkpoint |
| G8 Candidate C readiness passed | No | MD-013 verdict remains `TRAINING_BLOCKED` |
| G9 Written training authorization | No | No evidence file |

`request_training` raises `TrainingDenied`. Completing MD-016 is not G9. No gate was marked passed.
