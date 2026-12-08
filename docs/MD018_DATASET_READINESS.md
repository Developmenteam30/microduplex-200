# MD-018 dataset readiness

Recounted from the local manifests at 2:01 PM IST on 7 Dec 2026. No file was downloaded, modified, or deleted. Hinglish rows are 0. Two-channel conversational rows are 0. Overlap, interruption, and backchannel labels are 0.

## Local FLEURS

Location: `datasets/external/fleurs/manifest.jsonl` (4,722 train rows) and `eval_manifest.jsonl` (1,698 rows). Processed copies: 6,420 wav files under `datasets/processed/fleurs`.

Usable duration: 53,640.953 seconds, which is 14.900 hours.

| Language | Train seconds | Validation seconds | Test seconds |
| --- | ---: | ---: | ---: |
| Hindi | 20,608.244 | 2,198.511 | 4,364.084 |
| English | 23,255.866 | 1,224.235 | 1,990.013 |

Three sampled wavs (`en_us/00000.wav` through `00002.wav`) are mono, 24 kHz, 16-bit PCM. The manifest records the source as 16 kHz, linearly resampled. That rate matches the frozen EnCodec input rate. The files are one channel, so they are not a duplex pair. Speaker count is not in the manifest. Provenance is the local licence note: Hugging Face `google/fleurs` revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, card licence CC-BY-4.0. FLoRes sentence text is recorded separately as CC-BY-SA 4.0 and is not treated as covered.

Status: `LICENCE_REVIEW_REQUIRED`. The card licence is on disk. This project has not accepted it for training. Dataset acceptance is still off under the hold.

For a duplex companion, the same files are `NOT_SUITABLE`. They are one person reading a sentence. They contain no second channel, no interruption, no overlap, and no backchannel.

## What FLEURS can and cannot be asked to teach

| Task | Fit |
| --- | --- |
| Audio-token prediction | The waveforms can be encoded with the frozen EnCodec checkpoint. That use still needs an explicit acceptance of CC-BY-4.0 for this purpose, and a decision on whether the FLoRes text is involved at all. Token targets do not need the transcript. Acceptance is not recorded |
| Speech generation of read sentences | Same licence gap, plus a listening protocol. Success here would be read-sentence audio, not conversation |
| Turn-taking | The files have no turn labels and no second speaker |
| Full-duplex companion training | Not this corpus |

Permission for one row does not grant the next.

## Not on disk

Hinglish conversation, any two-channel conversation, and the public conversational corpora named in MD-014 are `NOT_PRESENT` as local audio. Their MD-014 licence notes were not raised. Switchboard, Fisher, AMI, IndicVoices, and GramVaani stay unaccepted. MUCS lectures and Project Vaani remain the wrong structure for duplex. LibriSpeech is still the unfetched marker `datasets/external/librispeech/en/NOT_DOWNLOADED.txt`.

No already-local dataset is `APPROVED_FOR_TRAINING` or `APPROVED_FOR_LIMITED_RESEARCH`.
