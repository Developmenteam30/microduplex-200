# MD-019 project reactivation decision

| Field | Value |
| --- | --- |
| Project | MicroDuplex-200 |
| Decision | `REMOVE_PROJECT_HOLD` |
| Previous status | `PROJECT_HOLD` |
| New status | `PROJECT_ACTIVE` |
| Decision authority | Project owner |
| Decision source | Explicit project-owner instruction in the current project conversation |
| Decision date | 7 December 2026 |
| Reason | Authorize continued project development and preparation instead of maintaining a blanket project hold |

No legal name, signature, or organisation is recorded. This decision does not approve the consent draft, does not name a data controller, and does not authorize training.

The live status is `project_status()` in `microduplex/project_gate.py`. It returns `PROJECT_ACTIVE` only when `reports/md019_project_status.json` matches this decision. Recruitment, recording, dataset acceptance, and training stay false while the blocker register is open.
