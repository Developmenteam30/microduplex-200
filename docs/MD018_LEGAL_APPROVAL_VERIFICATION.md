# MD-018 legal approval verification

Legal approval was not independently verified. The MD-018 request says a legal body has reportedly approved the revised consent and the commercial training framework. The repository has no document that is that approval.

Searched and read:

| Record | What it is |
| --- | --- |
| `datasets/collection/consent_review.json` | Version `md003a2-draft-1`. `approved` is false. `legal_review_completed` is false. Reviewer, date, and evidence are null. Scope is only `md003_codec_research` |
| `docs/MD015_REVISED_CONSENT_DRAFT.md` | Proposed text `md015-consent-draft-0`. A draft, unsigned |
| `docs/MD015_APPROVAL_MATRIX.md` | Every name, evidence reference, and timestamp is empty |
| `reports/md003a4_approval_status.json` | Status `not_submitted`. `approval_evidence_present` is false |
| `docs/DOWNLOAD_APPROVAL.md` | Download requests. None approved |

No file in the tree supplies an approval reference, an approval date, an approving body, a scope, conditions, an expiry, or a hash of an approved document. A sentence in the milestone request is not that file.

These uses are therefore **not in evidence**, not granted by this check: two-channel recording; Hindi, English, and Hinglish; commercial companion training; transcription and diarization; overlap, interruption, and backchannel annotation; checkpoints; evaluation; commercial distribution; retention and deletion; withdrawal; derived datasets and trained models; international processing.

The stored draft hash remains the unapproved template hash `9cfaed1f03f1ceeccdbd96cb3fa7fc015753eda66b06813b38f3be779f94e581`. That hash identifies the draft. It is not an approval hash.

Please put the approval document in the repository, or name the path where it already lives. The next check needs the file itself.
