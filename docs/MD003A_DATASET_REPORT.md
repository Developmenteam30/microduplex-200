# MD-003A dataset report

Date: 2026-12-02. Codec-only experiment MD-003 stays open. This pass adds speech-dataset checks. It does not train, freeze a model, download a teacher, or change the C1, C2, or C3 caps.

The C1 noise run in `reports/md003_c1_smoke.json` is rejected. Its loss is not evidence of speech quality.

## Pilot target

The proposed engineering pilot is 90 minutes: 30 Hindi, 30 English, and 30 Hinglish. That is a target for a later collection. It is not a production training-data claim, and it is not audio currently in the repository.

## What was inspected

- `datasets/schemas/conversation_manifest.schema.json` and `microduplex/manifest.py` still validate conversation manifests. Silent synthetic clips used by those tests stay valid there. Speech quality is a separate check in `microduplex/speech_qc.py` and `microduplex/speech_dataset.py`.
- `docs/MD003_LISTENING_PROTOCOL.md` still requires consented 24 kHz source recordings and human scores. None of those scores exist.
- `scripts/train_codec.py` still refuses to train unless a data path and a step count are passed. This pass did not call it.

## Checks

A clip is usable only when every gate below passes.

| Check | Rule |
| --- | --- |
| Consent | `consent_status` must be `approved` |
| Sample rate | File and metadata are 24 kHz |
| WAV integrity | 16-bit linear PCM, readable, frame bytes match the header |
| Channels | Mono, or stereo with two speaker hashes |
| Clipping | Fewer than 0.1% of samples at full scale |
| Silence | RMS at least 0.01 and a speech-level frame at least 0.02 |
| Background noise | Quiet-frame RMS at most 0.04 |
| Duration | 1 second to 30 minutes |
| Language | `hindi`, `english`, or `hinglish` |
| Script | Devanagari Hindi, Latin-script Hindi, English, or Hinglish, matching the transcript |
| Duplicates | Repeated recording id or identical PCM bytes |
| Speaker hash | Lowercase SHA-256 hex, not a raw name |
| Split | Train, validation, and test do not share a speaker hash |

These level gates are engineering filters. They are not the listening test in `docs/MD003_LISTENING_PROTOCOL.md`.

## Measured corpus

`datasets/manifests` has a README and no JSON or JSONL rows. `datasets/` contains no WAV, FLAC, or MP3 files. The validator was run with no manifest.

| Item | Result |
| --- | --- |
| Dataset file count | 0 |
| Usable recordings | 0 |
| Usable duration | 0 seconds (0 minutes) |
| Hindi / English / Hinglish | 0 / 0 / 0 minutes |
| Speaker count | 0 |
| Consent | Nothing to approve. Rejected rows: 0 |
| Train / validation / test | 0 / 0 / 0 |
| Failed-recording reasons | None. No rows were submitted |
| Ready for MD-003B | No |

Machine-readable copy: `reports/md003a_dataset_validation.json`.

## Tests

`python3 -m unittest discover -s tests` — 24 tests, all passed. New cases cover consent, sample rate, unreadable WAV, mono and stereo, channel count, clipping, silence, noise, duration, language, the four script forms, script mismatch, duplicate bytes, invalid speaker hash, and speaker leakage. The synthetic files exist only inside the test temporary directory and are not counted above.
