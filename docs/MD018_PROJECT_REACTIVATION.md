# MD-018 project reactivation

The project owner instructed, in the MD-018 request at 1:44 PM IST on 7 Dec 2026, that MicroDuplex-200 should leave the hold.

| Field | Record |
| --- | --- |
| Requested decision | Reactivate |
| Previous stored state | `PROJECT_HOLD` |
| Requested state | `PROJECT_ACTIVE` |
| Source | The owner's instruction in that request. No separate signed file was attached |
| Recorded at | `2026-12-07T08:31:39Z` (2:01 PM IST) |
| Responsible authority | Not named. The instruction does not give a person or an organisation |
| Signature | Pending |

The verification stamp is 2:01 PM IST.

The stored status was not changed. `project_status()` still returns `PROJECT_HOLD`. That function derives the status from the blocker register. Every blocker in `docs/MD003A5_BLOCKER_REGISTER.md` is still open: data controller, both contacts, retention and deletion, submission, authorised reviewer, approval decision, approval evidence, and an approved-document hash. A stored word cannot override those gaps. `PROJECT_ACTIVE` is not one of the allowed stored states. The allowed states are `PROJECT_HOLD`, `CONSENT_DRAFT`, `SUBMITTED_FOR_REVIEW`, `CHANGES_REQUESTED`, `APPROVED`, and `REJECTED`.

Leaving the hold, under `docs/MD003A5_PROJECT_HOLD.md`, needs a named controller, both contacts, retention and deletion terms, a real submission, an authorised approval, an evidence reference, and a document version whose SHA-256 matches. None of those arrived with the instruction. This note does not invent them.

Reactivation is not training authorization. Recruitment, recording ingestion, dataset acceptance, and training stay off.

Still open after a future evidenced lift: legal approval of the commercial consent, a dataset the licence and the task both allow, annotations for any conversational objective, the teacher question, and a written training authorization.
