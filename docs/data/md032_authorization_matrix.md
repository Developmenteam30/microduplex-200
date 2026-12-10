# MD-032 authorization matrix

Planning date: 2026-12-10. Every gate below is closed. One closed or future open gate does not open the next.

No candidate is accepted. `training_gate.evaluate` is unchanged and returns `DENY`.

## Current gates

| Gate | Current status | What would have to happen before it could change | What this milestone did |
| --- | --- | --- | --- |
| Legal review completed | false | A qualified legal reviewer, a real person and not this assistant, writes an opinion on the evidence named in `docs/data/md032_legal_decision_register.md`. `legal_review_completed` in `datasets/collection/consent_review.json` stays false until a separate consent decision, which this table does not make. | Recorded the missing evidence. Did not complete a review. |
| Dataset accepted | false | After that opinion, and after a technical/data review where the register requires one, the project owner accepts one named dataset in a written decision. Acceptance of one dataset is not acceptance of the others. | Left every candidate at `CANDIDATE_REMAINS_BLOCKED`. |
| External dataset download authorized | false | A later written approval names the dataset, the source, and the person who approved the download. `external_dataset_downloads_enabled` stays false until that future milestone changes the gate on purpose. | Did not authorize a download. Did not use a Hugging Face token. |
| Recruitment and recording authorized | false | A separate written approval covers participant recruitment or new recording. `recruitment_allowed` stays false. Consent `approved` stays false. | Did not recruit or record. |
| Training authorized | false | A separate written approval names the accepted dataset and authorizes training. `training_authorized` and `training_allowed` stay false. `training_gate.evaluate` must still be changed only by that later milestone, and only if its own evidence tests pass. | Did not train. Did not change the gate. |

## Stage order

1. Legal review asks only whether the evidence is sufficient to evaluate the candidate.
2. Dataset acceptance asks whether the project owner accepts that specific dataset after legal and technical review.
3. Download authorization asks whether a separate approval permits obtaining the data.
4. Training authorization asks whether a separate approval permits training on the accepted data.

Recruitment and recording are not a step on the public-dataset path. They stay closed on their own gate.

A completed legal review would not accept a dataset. An accepted dataset would not authorize a download. An authorized download would not authorize training. An authorized training run would not authorize recruitment.

## Per candidate

| Candidate | Legal review | Accepted | Download | Recruitment or recording | Training |
| --- | --- | --- | --- | --- | --- |
| NOTSOFAR-1 | Not completed | Not accepted | Not authorized | Not authorized | `DENY` |
| IndicVoices | Not completed | Not accepted | Not authorized | Not authorized | `DENY` |
| AMI Meeting Corpus | Not completed | Not accepted | Not authorized | Not authorized | `DENY` |
| Switchboard-1 Release 2 | Not completed | Not accepted | Not authorized | Not authorized | `DENY` |

## Flags that stay false

| Flag | Value | Where it lives |
| --- | --- | --- |
| `training_gate.evaluate` decision | `DENY` | `microduplex/training_gate.py` |
| `training_authorized` | false | same return value |
| `training_allowed` | false | `microduplex/project_gate.py` `project_status` |
| `recruitment_allowed` | false | same |
| `external_dataset_downloads_enabled` | false | same, hardcoded |
| Consent `approved` | false | `datasets/collection/consent_review.json` |
| `legal_review_completed` | false | same |

MD-032 does not edit those files.
