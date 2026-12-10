# Normalized conversation schema

This is a proposal. It is not implemented. No loader, model, or training path was changed.

The schema is the record a future authorized importer would have to produce before Candidate C could see real audio. The current `forward_loss` path still expects token tensors plus activity, turn, `companion_input`, `teacher_codes`, and `language_id`. Those tensors are a later encoding of this record. This document does not encode them.

## Clock

- Target sample rate: 24,000 Hz.
- Channels into the frozen EnCodec encoder: mono per speaker.
- Bitrate: 6 kbps.
- Active codebooks: 8.
- Frame rate: 75 Hz.
- Frame length: 320 samples, which is 13.333 ms.
- A label frame `n` covers source time `[n / 75, (n + 1) / 75)` after the audio has been placed on the 24 kHz clock.
- The source sample rate is stored. An 8 kHz telephone file is not described as 24 kHz.

Two speakers share one conversation clock. A mixdown is not a substitute for the two channels.

## Record

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `conversation_id` | string | yes | One dialogue. Stable across both speakers. |
| `speaker_id` | string | yes | Pseudonym. Not a legal name. |
| `channel_index` | int | yes | 0 or 1 for a pair. Extra meeting channels keep their own index and are not collapsed. |
| `language_id` | int | yes | Existing map only: 0 Hindi, 1 English, 2 Hinglish, 3 unspecified. |
| `transcript` | string | yes | Words heard. Empty when `unintelligible` is true. |
| `unintelligible` | bool | yes | True means the transcript is empty on purpose. |
| `start_s` | float | yes | Start on the conversation clock, seconds. |
| `end_s` | float | yes | End on that clock. End is greater than start. |
| `audio_asset` | string | yes | Reference to the unmixed speaker asset. Not the bytes. |
| `source_sample_rate_hz` | int | yes | Rate of `audio_asset` before any later resample. |
| `source_channels` | int | yes | Channels in that asset. |
| `speaker_activity` | spans | yes | Speech and silence for this speaker. Values 0 or 1, matching the existing activity head. |
| `overlap` | spans | no | Times when this speaker and another speaker are both active. Absent if the source has no such mark. |
| `turn_mode` | spans | no | Existing ids: 0 silence, 1 backchannel, 2 hold, 3 take floor. Absent if not marked. |
| `interruption` | events | no | `interrupted_span_id` and `incoming_span_id`. Absent if not marked. |
| `backchannel` | events | no | Short response while the other speaker continues. Absent if not marked. |
| `emotion` | string or null | no | Only if the source license allows that label. |
| `delivery` | string or null | no | Acted, read, spontaneous, or another publisher term. |
| `split` | string | yes | `train`, `validation`, or `test`. Assigned by a speaker-disjoint rule. Not random reshuffle of one speaker into two splits. |
| `license_id` | string | yes | The accepted license record. An unaccepted row cannot be loaded. |
| `natural_speech` | bool | yes | False for read, scripted, and synthetic rows. |

A missing optional field is omitted. It is not filled with zeros.

## Splits

- Train, validation, and test share no `speaker_id`.
- A conversation is in one split.
- Validation is not mixed into train.
- Read-speech rows may share the schema and must keep `natural_speech` false. They do not satisfy a conversational split.

## What the existing model can consume later

After a separate authorization, a prepared example can be built only from stored tokens and stored labels:

- `user_tokens` and `companion_tokens`: int64, shape `[frames, 8]`, ids in `0..1023`.
- `user_activity`, `companion_activity`: int64, shape `[frames]`, values in `{0, 1}`.
- `turn`: int64, shape `[frames]`, values in `{0, 1, 2, 3}`.
- `companion_input`: frame 0 zero, then the previous companion frame.
- `teacher_codes`: a clone of `companion_tokens`.
- `language_id`: the integer above.

That conversion is not built here. It must not resample labels independently of the audio, and it must not call the synthetic generator as a fallback.

## Encoding note

EnCodec remains frozen. This schema does not change the checkpoint, the adapter, or the 6 kbps setting. Source audio below 24 kHz would have to be resampled in a later, reviewed step. That resample is a quality risk, especially for 8 kHz telephone speech, and it is not authorized by this proposal.
