# MD-013 data readiness

No dataset was downloaded. No audio file was rewritten. Conversational training rows on disk: 0. The project usable-minute record is Hindi 0, English 0, Hinglish 0. Usable consented recordings: 0.

## Local FLEURS

The manifests already on disk were counted again.

| Manifest | Rows | Usable Hindi | Usable English | Hinglish |
| --- | ---: | ---: | ---: | ---: |
| train | 4,722 | 1,835 | 2,250 | 0 |
| validation and test | 1,698 | 584 | 279 | 0 |

Usable durations, summed from the manifest fields and not rounded down:

| Split | Seconds |
| --- | ---: |
| Hindi train | 20,608.244 |
| English train | 23,255.866 |
| Hindi validation | 2,198.511 |
| Hindi test | 4,364.084 |
| English validation | 1,224.235 |
| English test | 1,990.013 |
| Total usable | 53,640.953 |

That total is 14.900 hours of read speech. Processed wav files: 6,420. The first train row has `speaker_pseudonym` null, original rate 16,000 Hz, processed rate 24,000 Hz, and no user or companion path. The licence record names CC-BY-4.0 for the FLEURS card. It also records that FLoRes sentence text is CC-BY-SA and is not covered by that tag.

These rows do not establish overlap, interruption, backchannels, conversational turn-taking, Hinglish, or speaker-independent conversation.

## Missing categories

Hindi two-channel conversation, English two-channel conversation, Hinglish conversation, overlap annotations, interruption annotations, backchannel annotations, speaker ids, segment timestamps, separate user and companion channels, and an approved consent or licence for any conversation.

## Manifest the future corpus has to carry

`conversation_id`, `sample_rate`, `user_audio_path`, `companion_audio_path`, `language`, `speaker_ids`, `segments` with `segment_start_ms`, `segment_end_ms`, `speaker`, `event_type`, and `transcript`, plus `consent_id`, `consent_version`, `licence_reference`, `split`, and `provenance_reference`.

No consent id was created for this schema. The existing MD-010 screen still rejects a row that lacks two channels, two speakers, an approved active consent id, and the joint label flags.
