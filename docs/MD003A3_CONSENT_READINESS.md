# MD-003A3 consent readiness

Date: 2026-12-02. Review tracking and the withdrawal workflow are in place. Consent has not been approved. No participants have been recruited. No recordings exist. MD-003B is not ready.

The checklist in `datasets/collection/consent_review.json` is a tracking list. It is not legal approval, not a privacy decision, and not evidence that an institutional review has been completed or waived.

## Consent version

Exact document: `datasets/collection/recording_consent_template.md`

Exact version: `md003a2-draft-1`

Legal review: not completed.

Approval evidence: none. `approval_evidence` is null, and the gate stays shut when that file is missing.

Permission scope: `md003_codec_research` only.

An authorised reviewer would have to approve this exact version, accept every checklist item, and leave an evidence file. Setting `checklist_is_legal_approval` does not open the gate. Recruitment and MD-003B stay blocked.

## Checklist

| Item | In the draft | Reviewer accepted |
| --- | --- | --- |
| Purpose and permitted use | Stated as a proposal | No |
| `md003_codec_research` scope | Named as the only use | No |
| Voluntary participation | Refusal is described | No |
| Recording and processing | WAV, transcript, labels, prompt id, and hash are listed. Storage location and who can open the files are not. | No |
| Withdrawal | Deletion steps are described. The draft does not say that deletion leaves an already-trained model unchanged. | No |
| Retention and deletion | No retention period is set | No |
| Third-party access and sharing | Sale and public release are refused. No access list is named. | No |
| Contact and complaints | Not in the draft. No contact is invented here. | No |
| Further legal or institutional review | The draft says review is required. This file cannot decide whether more review is required. | No |

## Future consent records

A row needs a consent id, `consent_version` equal to `md003a2-draft-1`, `permitted_use` equal to `md003_codec_research`, a UTC `consent_timestamp`, and `withdrawal_status` of `active` or `withdrawn`. Missing ids, placeholder ids, a different version, any other permission, a missing timestamp, and withdrawn rows are rejected. Speech checks are unchanged.

## Withdrawal

`microduplex/withdrawal.py` finds every row whose `speaker_hash`, `speaker_a_hash`, or `speaker_b_hash` matches the pseudonym hash. Those rows are marked withdrawn and quarantined. The next validation run excludes them. Other speakers stay. The audit stores the hash, the recording ids, and the file paths. It does not store a name.

Quarantine or deletion does not undo a model already trained on the audio. No participant audio has been used for training.

## Measured state

| Item | Result |
| --- | --- |
| Dataset files | 0 |
| Manifest rows | 0 |
| Usable recordings | 0 |
| Usable duration | 0 minutes |
| Speakers | 0 |
| Hindi / English / Hinglish | 0 / 0 / 0 minutes |
| Participants recruited | 0 |
| Training started | No |
| Ready for recruitment | No |
| Ready for MD-003B | No |

Machine-readable copy: `reports/md003a3_readiness.json`.

## Tests

`python3 -m unittest discover -s tests` — 34 tests, all passed. New cases cover version mismatch, wrong permission scope, missing consent id, missing timestamp, withdrawn consent, unapproved consent status, the unapproved review file, a checklist that still fails without evidence, withdrawal exclusion, and speaker-hash association, including a stereo guest channel. Fixtures stayed in temporary directories.

## Blockers

- No authorised reviewer has approved `md003a2-draft-1`.
- No approval evidence file exists.
- Contact, retention, storage, and third-party access are still open.
- No participants and no recordings.
- MD-003B remains blocked.
