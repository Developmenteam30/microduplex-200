# Dataset requirements

These requirements are the existing product locks. This document does not weaken them and does not approve data.

## Product locks

- Fully offline inference on Android and iOS, mid-range phones.
- Hindi, English, and Hinglish.
- Simultaneous listening and speaking. A recognizer followed by a synthesizer does not qualify.
- Interruptions, barge-in, overlapping speech, backchannels, and turn-taking.
- Neural package strictly below 200,000,000 bytes.
- CPU-only training on the existing Windows desktop: AMD Ryzen 5 5500GT, 16 GB RAM, no NVIDIA GPU, no cloud GPU, no rented compute.
- Frozen EnCodec path: 24 kHz, 6 kbps, 8 active codebooks, 75 frames per second, 320 samples per frame (13.333 ms).

Language ids already fixed in code: Hindi 0, English 1, Hinglish 2, unspecified 3. Turn ids already fixed: silence 0, backchannel 1, hold 2, take floor 3. This research does not add classes.

The current canonical dataset is synthetic tones and silence. It cannot support any language or conversation claim.

## What real data must contain

Each future recording is two sides on one clock. A missing duplex mark stays missing. It is not stored as a negative.

Required before a row can be reviewed for acceptance:

- Conversation id, two speaker ids, and a language id from the existing map.
- A transcript, or an explicit unintelligible mark with an empty transcript.
- Start and end on the shared clock.
- Separate activity for each speaker.
- Overlap, interruption, and backchannel marks where those events occur.
- Audio that can be prepared as 24 kHz for the frozen encoder. The source rate is retained in the schema so a later upsample is visible.
- A speaker-disjoint train, validation, and test split.

Read speech may later support pronunciation only. It is not conversational speech and it does not fill the duplex fields.

Hinglish is a language value. A Hindi transcript that happens to contain English words is not automatically Hinglish.

## Phased plan

Hour counts from `docs/MD017_DATA_REQUIREMENTS.md` are planning assumptions, not requirements: 2 hours for a loss-curve probe, 20 for a first multi-pair prototype, 100 as a reviewer-replaceable commercial floor. Verified conversational hours on disk remain 0. No new hour minimum is set here.

### Phase 1 — pronunciation coverage

- Data: read or scripted Hindi and English from a source whose license and consent a reviewer has accepted. Hinglish read material was not verified.
- Labels: transcript, language id, speaker id. No invented overlap.
- Format: the schema in `normalized_conversation_schema.md`, with duplex fields absent rather than zero.
- Checks: sample rate recorded, clipping and silence rejected, speaker-disjoint split, license file stored beside the audio.
- Risks: read speech teaches pronunciation and can be mistaken for conversation. Common Voice forbids re-hosting and speaker identification.
- License: a named acceptance. Public availability is not acceptance.
- Dependency: G2 and G4. Downloads stay off until then.

### Phase 2 — natural multi-speaker conversation

- Data: two or more speakers on a shared clock, in Hindi, English, or a later verified Hinglish set.
- Labels: speaker ids, transcripts, timestamps. Activity can be derived only from an explicit speech span.
- Format: one asset per speaker channel, plus the mix only as a reference.
- Checks: channels are not copies of each other. Telephone 8 kHz stays marked as 8 kHz.
- Risks: role-play meetings and prompted speech are not the same as unscripted talk. IndicVoices mixes read, extempore, and conversation.
- License: LDC sets need a signed agreement. CC BY sets still need a privacy reading.
- Dependency: Phase 1 is not a prerequisite for collecting conversation, but pronunciation data must not be substituted for it.

### Phase 3 — turn-taking

- Data: conversations whose publisher or a project annotator marks dialogue acts or turns.
- Labels: the existing turn ids, applied only where the evidence supports them.
- Format: frame labels at 75 Hz after the audio is on the 24 kHz clock. Source timestamps stay in seconds.
- Checks: a turn label has a start and an end. Silence is an explicit span.
- Risks: Switchboard dialog acts use a different tag set. Mapping those tags onto `silence`, `backchannel`, `hold`, and `take_floor` is a later reviewed crosswalk, not an automatic rewrite.
- License: the annotation layer has the same rights limits as the audio it describes.
- Dependency: Phase 2 audio. The crosswalk is unwritten.

### Phase 4 — overlap, interruption, and backchannel

- Data: recordings that contain simultaneous speech, or an annotation that marks it. NOTSOFAR metadata is the only fetched source that names overlap scenarios and short overlapping utterances.
- Labels: overlap interval, interrupted span, incoming span, and backchannel span.
- Format: events in seconds, then frame masks. Overlap is not deleted to force one speaker.
- Checks: a backchannel is not relabelled as a floor change. A cut-off word stays as heard.
- Risks: two telephone channels can contain overlap without a label. Absence of a label is not absence of the event, and it is also not permission to invent one.
- License: same as the parent audio.
- Dependency: Phase 2. A simulated mixture of read speech was not verified in this pass and is not a substitute.

### Phase 5 — expressive delivery

- Data: emotion or delivery labels only where the license allows that use.
- Labels: optional emotion or delivery. They do not replace turn labels.
- Format: optional fields. Missing stays missing.
- Checks: acted sessions are marked acted. IEMOCAP cannot be used commercially under its release form.
- Risks: emotion labels from meetings are partial. AMI says those annotations are more limited than the transcription.
- License: commercial use must be stated by the publisher or by a written grant.
- Dependency: Phases 2 and 3. Personality conditioning is not authorized by this document.

## Governance still missing

Project status is `PROJECT_ACTIVE` for engineering. That status does not open data or training.

| Gate | State | What is missing |
| --- | --- | --- |
| G1 Revised consent | Not passed | `datasets/collection/consent_review.json` has `approved` false and `legal_review_completed` false. No reviewer is named. |
| G2 Data-use rights | Not passed | No corpus is accepted for training. |
| G3 Project hold | Removed for engineering | The hold removal does not authorize training. `training_blocked` remains true. |
| G4 Collection or download | Not passed | `external_dataset_downloads_enabled` is false. Recruitment is false. |
| G5 Provenance | Not passed | Conversational rows on disk: 0. |
| G6 Annotations | Not passed | No approved overlap, interruption, or backchannel set. |
| G7 Teacher | Not passed | No teacher checkpoint is approved. |
| G8 Candidate C readiness | Not passed | The stored readiness verdict was not changed. |
| G9 Written training authorization | Not passed | No named authorization. |

Also missing before any real-data use:

- A legal reviewer who accepts one named corpus, its license version, its consent, and its effect on a commercial model.
- A data controller, retention terms, and a withdrawal path that tells a participant a trained model is not undone by deleting a file.
- A written statement that personality, privacy, and publicity rights are covered where the CC deed says those rights may remain.
- For LDC data, a signed non-member agreement or a for-profit membership before any commercial use.
- For GramVaani, written permission from contact@gramvaani.org before commercial use.
- For Common Voice, a decision on the no-rehost and no-identification terms.
- A download authorization separate from this research note.

No dataset is marked accepted.

## CPU training implications

No throughput is claimed for this Windows machine. The only published Candidate C timing in the repo was measured on an Apple M1 with 8 GB of RAM, not on this Ryzen. That timing is not reused as a Windows rate.

What is known here:

- Candidate C is 3,982,720 parameters. The weight file is small relative to 16 GB.
- An Adam-style optimizer was not constructed in this milestone. Its state would be a second and third copy of the weights. That is still small beside 16 GB. Activations, EnCodec, and the dataloader were not measured as a training step on this desktop.
- A one-second synthetic EnCodec pass was measured earlier on this CPU. That is not a training rate.
- The machine has no NVIDIA GPU. CUDA is unavailable in `.venv-windows-cpu`. No cloud or rented device is part of the plan.

Staged feasibility, after a future written authorization, and not started now:

1. Keep using the canonical synthetic set for interface tests.
2. Measure one authorized batch of size 1 at 150 frames on this CPU. Record wall time and process RSS. Stop if the process approaches the 16 GB machine limit. Do not extrapolate that cell to an epoch.
3. Only if that cell fits, measure 600 and then 1200 frames. The M1 notes showed RSS rising with context. This Ryzen has not been measured.
4. Encode real audio only after G4. Store tokens so later steps do not re-encode. Do not treat encoding time as training throughput.
5. A multi-hour conversational run is not scheduled. If the measured cell does not fit, the plan stops. It does not rent a GPU.

No training was started.
