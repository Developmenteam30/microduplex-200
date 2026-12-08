# MD-003A2 corpus acquisition

Status: specification and blank collection materials only. No participant has been recorded. The consent text is a draft and requires appropriate review before anyone is asked to agree or speak. This document does not claim that a privacy law, an ethics board, or an institutional policy has been satisfied.

The codec experiment is unchanged. C1, C2, and C3 sizes stay as experimental caps. Training is not started. No teacher model is downloaded. No codec is frozen.

## Consent and permitted use

A recording can enter the corpus only when all of the following are true:

- A reviewer has accepted the consent wording, the storage location, the retention period, and the deletion procedure. `datasets/collection/recording_consent_template.md` is not that acceptance. Its version string is `md003a2-draft-1`.
- The participant agreed to that reviewed form before the take.
- The manifest row uses a consent record id assigned for that agreement. Placeholder ids such as `template` or `example` are rejected.
- `consent_status` is `approved`, `withdrawal_status` is `active`, and `consent_version` is the reviewed version.
- `permitted_use` is exactly `md003_codec_research`.

The proposed research use is reconstruction testing for this codec in Hindi, English, and Hinglish. The draft does not permit selling recordings, publishing raw audio, or identifying a speaker. Any other use needs a new consent decision. Until review is finished, the permitted-use field describes the intended limit. It is not a licence grant.

The manifest must not store a name, email, phone number, address, date of birth, or government id. The paper form that links a person to a consent record id stays outside this repository.

## Audio format

- WAV, 16-bit linear PCM, 24,000 Hz.
- Mono for one speaker.
- Stereo only when two consented speakers occupy the two channels.
- Duration from 1 second to 30 minutes.
- The existing clipping, silence, and background-noise gates still apply. They are engineering filters, not a listening test.

## Languages and scripts

| Language label | Script label | Transcript |
| --- | --- | --- |
| `hindi` | `devanagari` | Devanagari, no Latin letters |
| `hindi` | `latin_hindi` | Latin letters, no Devanagari |
| `english` | `english` | Latin letters, no Devanagari |
| `hinglish` | `hinglish` | Latin letters; mixed Devanagari is allowed only when Latin is also present |

## Speaker identity

The collector assigns a pseudonym that is not the person's name. The manifest stores `speaker_hash`, the lowercase SHA-256 hex digest of that pseudonym, and `speaker_hash_method` = `sha256-pseudonym`.

A hash of a real name is a poor substitute: short names can be guessed. Do not hash the legal name. Do not put the pseudonym itself in the manifest or in git. The map from person to pseudonym is a private local file, deleted when consent is withdrawn.

Stereo rows use `speaker_a_hash` and `speaker_b_hash` under the same rule.

## Manifest

Real rows go in `datasets/manifests/` as JSON or JSONL. `datasets/collection/manifest_template.json` stays empty and is not corpus data.

Each row needs the speech fields already enforced by `microduplex/speech_dataset.py`, plus:

- `consent_record_id`
- `consent_version`
- `permitted_use`
- `withdrawal_status`
- `speaker_hash_method`
- `prompt_id`

`scripts/validate_speech_dataset.py` runs the existing gates. `scripts/validate_acquisition.py` runs those same gates and then the consent-workflow gates. A row that fails either command is not usable.

## Splits

Splits are `train`, `validation`, and `test`. A speaker hash may appear in only one split. Clips are not shuffled across splits independently of the speaker.

For this pilot, collect at least six speakers for each language. Put at least one speaker only in validation and at least one other speaker only in test. The remaining speakers stay in train. No speaker should supply more than a quarter of that language's usable minutes. Thirty minutes from one voice, or thirty minutes of the same written sentence, would make a later listening score look like a property of the codec when it is only a property of that voice or that sentence.

A single speaker lets the decoder fit one vocal tract. Repeated scripted lines let it fit a handful of waveforms. Neither result says whether a new speaker, a new sentence, a pause, a faster pace, or a short overlap survives. The listening protocol needs those cases.

## Rejection

The acquisition pass rejects a row, without turning off older checks, when:

- consent is missing, not approved, withdrawn, or tied to a placeholder id
- the consent version or permitted use does not match this spec
- a raw identity field is present
- the speaker hash is not SHA-256 hex, or the hash method is not `sha256-pseudonym`
- the same recording id or the same PCM bytes appear twice
- the same speaker hash appears in two splits
- the WAV is missing, not 24 kHz, not 16-bit PCM, not mono or stereo, clipped, silent, too noisy, or outside the duration limits
- the language, script, or transcript disagree

## Retention, deletion, and withdrawal

No retention period is stated here. The reviewer sets the period before collection starts. Audio lives outside git, under `datasets/audio/`.

On withdrawal, or when the retention period ends:

1. Mark the row withdrawn. Do not leave it `approved`.
2. Delete the WAV.
3. Remove the manifest row.
4. Delete the private pseudonym and consent-id link.
5. Re-run both validators. The usable count must fall, and the content hash must be absent.

The MD-003A3 withdrawal step also quarantines the file and writes an audit record of the speaker hash and recording ids only. Deleting or quarantining a take does not undo a model that was already trained on it. No codec has been trained on participant audio.

Deleting a file while leaving an approved row in the manifest is incomplete. The next validation run should fail that row as a missing file rather than count it.
