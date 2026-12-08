# MD-015 training authorization gates

All nine gates are not passed. Passing one does not pass the next. Training stays unauthorized.

| Gate | Requirement | Current evidence | Passed |
| --- | --- | --- | --- |
| G1 | Revised consent approved | `md015-consent-draft-0` is a draft. Stored consent `md003a2-draft-1` is unapproved and codec-only. | No |
| G2 | Data-use rights verified | MD-014 statuses unchanged. No rights-holder letter has been sent or answered. | No |
| G3 | Project hold formally lifted | Status is `PROJECT_HOLD`. This package does not edit that file. | No |
| G4 | Collection or download separately authorized | Recruitment disabled. Downloads not authorized. | No |
| G5 | Dataset provenance verified | Local conversational rows: 0. FLEURS remains read speech. | No |
| G6 | Conversational annotation verified | Overlap, interruption, and backchannel labels: 0 | No |
| G7 | Teacher supervision ready | No teacher checkpoint. Distillation weight remains 0. | No |
| G8 | Candidate C training-readiness review passed | MD-013 verdict remains `TRAINING_BLOCKED` | No |
| G9 | Explicit written training authorization | No evidence reference and no timestamp | No |

G8 is a technical review of the shape, the loss, and the hardware notes already written. It still needs G1 through G7. G9 is a named person's written authorization after G8, not a script exit code.
