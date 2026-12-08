# MD-010 data requirements

Inventory only. Nothing was downloaded and nobody was recruited.

| Gate | Status |
| --- | --- |
| fleurs_hindi_read_speech | PARTIAL |
| fleurs_english_read_speech | PARTIAL |
| hinglish_conversational | BLOCKED |
| consented_recordings | BLOCKED |
| two_channel_shared_clock | BLOCKED |
| overlap_labels | BLOCKED |
| interruption_labels | BLOCKED |
| backchannel_labels | BLOCKED |
| teacher_checkpoint | BLOCKED |
| project_hold | BLOCKED |

Local FLEURS train manifest rows: 4722. Eval manifest rows: 1698. Processed wav files: 6420. Hinglish rows in those manifests: 0.

Usable read-speech durations already on disk, seconds:

- english|train: 23255.866
- hindi|train: 20608.244
- english|test: 1990.013
- english|validation: 1224.235
- hindi|test: 4364.084
- hindi|validation: 2198.511

Consent version `md003a2-draft-1` is approved: False. Recorded usable minutes in the MD-003A3 readiness file: {"hindi": 0.0, "english": 0.0, "hinglish": 0.0}. Usable recordings: 0. Recruitment started: False.

FLEURS is one-speaker read speech. A row there does not supply a second channel, an overlap span, an interruption, a backchannel, or Hinglish. The joint manifest accepts a row only when both speakers, an approved active consent id, 24 kHz, two channels, and all seven label flags are present. A speaker or recording id that appears in train and in validation or test is rejected. A synthetic row is rejected unless a harness explicitly allows it, and that allowance is not a training set.

FLEURS counts are read-speech rows already on disk. They are not duplex labels and were not downloaded by this run.

