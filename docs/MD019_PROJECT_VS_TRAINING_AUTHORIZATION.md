# MD-019 project status and training authorization

These are separate.

| Activity | Status |
| --- | --- |
| Project development | Enabled |
| Engineering work | Enabled |
| Documentation | Enabled |
| Synthetic testing | Enabled |
| Training pipeline preparation | Enabled |
| Project status | `PROJECT_ACTIVE` |
| Real participant recruitment | Disabled |
| Participant recording | Disabled |
| External dataset downloads | Disabled |
| Unapproved dataset processing | Disabled |
| Candidate C training | Blocked |
| Candidate C optimizer steps | 0 |
| Training authorization | Not granted |

`request_training()` raises `TrainingDenied`. Setting an environment variable does not change that. A dataset row is accepted for real training only when the authorization report says `ALLOW`, and this repository does not produce that report.

Frozen assets were not edited: d1, the EnCodec checkpoint, the streaming adapter, and `configs/candidate_c_training.yaml`.
