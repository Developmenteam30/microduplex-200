# MD-003A2 acquisition report

Date: 2026-12-02. The collection specification and blank templates are ready. No recordings were collected. MD-003B is not ready. Training was not started, no codec was frozen, and the C1, C2, and C3 caps were not changed.

Machine-readable copy: `reports/md003a2_acquisition.json`.

## Specification

`docs/MD003A2_CORPUS_ACQUISITION.md` defines the draft consent limits, the 24 kHz WAV rules, Hindi / English / Hinglish script labels, pseudonymous SHA-256 speaker hashes, manifest fields, speaker-independent splits, rejection rules, and withdrawal. The consent text is draft `md003a2-draft-1`. It still needs appropriate review. This report does not claim that review has happened (`legal_review_completed` is false).

## Collection targets

These are targets, not inventory.

| Language | Target | Collected |
| --- | --- | --- |
| Hindi | 30 minutes | 0 minutes |
| English | 30 minutes | 0 minutes |
| Hinglish | 30 minutes | 0 minutes |

The plan asks for at least six speakers per language, with validation and test speakers absent from train, and no speaker above a quarter of that language's minutes. One speaker, or one repeated sentence, would not support a codec claim.

## Required metadata

A future row needs `recording_id`, `audio_path`, `sample_rate` 24000, `language`, `script`, `transcript`, `consent_status`, `consent_record_id`, `consent_version`, `permitted_use`, `withdrawal_status`, `speaker_hash`, `speaker_hash_method`, `prompt_id`, and `split`. Names and contact details are rejected.

## Consent workflow

Blank form: `datasets/collection/recording_consent_template.md`. Do not record until a reviewer accepts it. After a real agreement, store only the consent record id and the speaker hash in the manifest. Withdrawal deletes the WAV, removes the row, deletes the private identity link, and requires both validators to be run again.

## Validation integration

`scripts/validate_acquisition.py` loads real rows from `datasets/manifests/` and runs `validate_speech_entries` before the new consent checks. The empty template at `datasets/collection/manifest_template.json` is not part of that corpus. Template rows: 0. Speech gates are unchanged. Silence still fails.

## Measured corpus

| Item | Result |
| --- | --- |
| Dataset file count | 0 |
| Manifest rows | 0 |
| Usable recordings | 0 |
| Usable duration | 0 seconds (0 minutes) |
| Speakers | 0 |
| Train / validation / test | 0 / 0 / 0 |
| Ready for MD-003B | No |

## Tests

`python3 -m unittest discover -s tests` — 28 tests, all passed. New cases cover the empty template, a complete metadata row, missing and placeholder consent ids, withdrawal, a raw name field, and the existing silence rejection.

## Blockers

- The consent text has not been reviewed.
- No participant has been recorded.
- `datasets/manifests/` has no consented rows.
- MD-003B stays blocked until a reviewed corpus passes validation.
