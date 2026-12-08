# MD-003A5 project hold

Current project status, recorded by the project owner on 7 December 2026: **PROJECT_ACTIVE**. The decision is `REMOVE_PROJECT_HOLD` in `docs/MD019_PROJECT_REACTIVATION_DECISION.md`. That decision is not a legal approval and does not authorize recruitment or training.

The record below is the 2026-12-02 hold. It stays here so the previous state is visible. Participant recruitment | No.

Date of this record: 2026-12-02T12:50:06Z. The project status at that date was **PROJECT_HOLD**. That status was derived from the missing external evidence. It is not an approval, and a checklist or a passing test does not change it.

The consent file was not modified. Its SHA-256 still matches the stated draft hash.

## Status

Allowed states are `PROJECT_HOLD`, `CONSENT_DRAFT`, `SUBMITTED_FOR_REVIEW`, `CHANGES_REQUESTED`, `APPROVED`, and `REJECTED`. The repository is on `PROJECT_HOLD`. The earlier file `reports/md003a4_approval_status.json` records `not_submitted`. No approval event was added.

| Operation | Allowed |
| --- | --- |
| Participant recruitment | No |
| Recording ingestion | No |
| Dataset acceptance | No |
| MD-003B training | No |

`scripts/train_codec.py` refuses `--data` while this hold is in force. A synthetic-noise graph check can still run, and it still cannot pass the listening gate.

## Verified in the repository

| Fact | Value |
| --- | --- |
| Consent version | `md003a2-draft-1` |
| Draft SHA-256 | `9cfaed1f03f1ceeccdbd96cb3fa7fc015753eda66b06813b38f3be779f94e581` |
| Hash matches the stated draft | Yes |
| Approved-document SHA-256 | None |
| Participants | 0 |
| Recordings | 0 |
| Usable minutes | 0 |
| Manifest rows | 0 |
| Training started | No |

## Not recorded, because they have not happened

Data-controller designation, participant contact, withdrawal contact, retention period, consent submission, authorised reviewer, approval decision, approval evidence, approved-document hash, recruitment, accepted recordings, and MD-003B training.

## Evidence log

One event is recorded, from this hold:

- Type: `project_hold_recorded`
- Timestamp: `2026-12-02T12:50:06Z`
- Document version: `md003a2-draft-1`
- Document SHA-256: the draft hash above
- Evidence reference: none
- Status before: `not_submitted`
- Status after: `PROJECT_HOLD`

No approval was backdated.

## Leaving the hold

Recruitment can open only when a named data controller, both contacts, retention and deletion terms, a real submission, an authorised approval, an evidence reference, and the exact version and matching SHA-256 are all present. Training can open only after that, and only with real consented recordings, passing speech validation, valid splits, and no speaker leakage. An in-memory check of those rules does not change this repository. Those requirements still block recruitment and training. They do not keep the project itself on `PROJECT_HOLD`. The live status is `PROJECT_ACTIVE`.

Machine-readable copy: `reports/md003a5_project_status.json`. Blockers: `docs/MD003A5_BLOCKER_REGISTER.md`.

## Tests

`python3 -m unittest discover -s tests` — 40 tests, all passed. They cover the default hold, missing controller, contacts, and retention, an unsubmitted draft, missing approval evidence, a hash mismatch, blocked recruitment, ingestion, and training, invalid transitions, and a future transition that opens only when every evidence requirement is present. That future case is not written into the project status. No participant records were created.
