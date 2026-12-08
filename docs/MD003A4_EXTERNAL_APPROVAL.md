# MD-003A4 external approval

Date: 2026-12-02. The milestone is not complete. `md003a2-draft-1` was not submitted to an authorised reviewer, and it is not approved.

A passing test suite does not approve the document. The checklist does not approve it. No reviewer identity was created for this report.

## Who is responsible

The repository does not name an organisation or a person responsible for participant data. No data controller, participant contact, or withdrawal contact is recorded. Inventing one would be a fabricated identity, so those fields are empty.

## Retention and deletion

No retention period is recorded. The technical withdrawal path can mark a speaker hash withdrawn and quarantine a file. That is not a retention decision, and it does not undo a model already trained on the audio. No participant audio has been used for training.

## Submission

The exact file is `datasets/collection/recording_consent_template.md`. It was not changed and it was not sent. There is no named reviewer who could receive it.

Draft SHA-256:

`9cfaed1f03f1ceeccdbd96cb3fa7fc015753eda66b06813b38f3be779f94e581`

There is no hash of an approved document. A later change to this text needs a new version. This draft must not be overwritten in place after a review.

## Decision

| State | Recorded |
| --- | --- |
| Draft submitted | No |
| Review pending | No |
| Changes requested | No |
| Approved | No |
| Rejected | No |

Decision, reviewer, authority, review date, conditions, and evidence reference are all empty. Legal review remains incomplete.

## Recruitment

Recruitment is disabled. The gate stays shut unless an evidenced approval names a real reviewer and authority, matches this version, matches the draft hash above, includes the controller, both contacts, and a retention period, and the existing review gate is also approved. None of those are true.

| Item | Result |
| --- | --- |
| Participants | 0 |
| Recordings | 0 |
| Usable minutes | 0 |
| Manifest rows | 0 |
| Training | Not started |
| Ready to recruit | No |
| Ready for MD-003B | No |

Machine-readable copy: `reports/md003a4_approval_status.json`.

## Tests

`python3 -m unittest discover -s tests` — 36 tests, all passed. The new tests check that this repository record is unsubmitted, that a placeholder reviewer cannot open recruitment, and that a hash mismatch, a missing retention period, an automatic-approval flag, or a still-closed review gate cannot open it.

## What remains blocked

An authorised person still has to be identified, supply the contact and retention terms, review this exact file, and leave evidence. Until that evidence is linked to `md003a2-draft-1` and the hash above, recruitment stays off.
