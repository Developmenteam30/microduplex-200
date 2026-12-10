# MD-030 dataset research

Date of page reads: 2026-12-10. No file from these datasets was downloaded. Fields not stated on the cited page are `UNKNOWN`. A secondary catalogue is not evidence.

The project gate remains `DENY`. Dataset status: `CANDIDATES_IDENTIFIED_PENDING_APPROVAL`. No row is accepted.

## Switchboard-1 Release 2

- Source: https://catalog.ldc.upenn.edu/LDC97S62
- License text: https://catalog.ldc.upenn.edu/license/ldc-non-members-agreement.pdf and https://www.ldc.upenn.edu/data-management/using/licensing
- Language: English.
- Duration: approximately 260 hours.
- Speakers: 543 (302 male, 241 female).
- Conversations: around 2,400 two-sided telephone conversations.
- Sample rate: 8000.
- Channels: 2-channel ulaw.
- Speaker ids: yes. The catalog describes speaker attribution tables.
- Timestamps: the catalog does not list word times on this release. Later ISIP alignments are named as available at ISIP. Word-level timestamps in this release: UNKNOWN.
- Transcripts: orthographic transcripts exist and were revised. The catalog points to ISIP for the latest revision.
- Turn labels: the catalog update of September 2008 says the Switchboard Dialog Act Corpus is in the documentation. It covers 1,155 five-minute conversations, about 205,000 utterances, 1.4 million words, and about 60 SWBD-DAMSL tags.
- Overlap: UNKNOWN. Not named.
- Interruptions: UNKNOWN. Not named.
- Backchannels: UNKNOWN. The tag inventory is not printed on the catalog page.
- Emotion labels: UNKNOWN.
- License: LDC User Agreement for Non-Members.
- Commercial use: not for a non-member. A commercial product requires for-profit membership and applicable fees before release. The licensing page says not-for-profit members, government members, and non-members cannot use LDC data in a commercial product.
- Derivative training: noncommercial research and technology development is the non-member grant. Commercial technology development is not.
- Redistribution: no publish, copy, or redistribute outside the user’s research group, except limited excerpts in research documents.
- Attribution: appropriate reference. Suggested citation is on the catalog page.
- Consent and privacy: UNKNOWN. The agreement is not a privacy waiver.
- Access: signed agreement and the catalog fee. Membership year listed as 1993, 1997.
- Class: `REQUIRES WRITTEN PERMISSION`.
- Scores: language VERIFIED. Naturalness VERIFIED as telephone conversation. Speaker diversity VERIFIED at 543 speakers. Turns PARTIALLY VERIFIED. Overlap, interruption, backchannel, emotion UNKNOWN. Timestamp quality UNKNOWN. Audio quality PARTIALLY VERIFIED at 8 kHz telephone. License PARTIALLY VERIFIED.

## Fisher English Training Speech Part 1

- Source: https://catalog.ldc.upenn.edu/LDC2004S13
- License: same LDC non-member agreement and licensing page as Switchboard.
- Language: English.
- Duration: 984 hours in Part 1. The same page says both parts together are 11,699 conversations and approximately 1,960 hours. Part 2 speech is named as LDC2005S13. That page was not opened.
- Speakers: Part 1 speaker count UNKNOWN. The page gives the whole collection as 6,813 female and 5,104 male participants.
- Conversations: 5,850 audio files in Part 1, each up to 10 minutes.
- Sample rate: 8000.
- Channels: two-channel mu-law in NIST SPHERE. Shorten compression is applied.
- Speaker ids: the page says speaker information is in the companion transcript corpus.
- Timestamps: UNKNOWN.
- Transcripts: separate item, Fisher English Training Speech Part 1, Transcripts, LDC2004T19.
- Turns, overlap, interruptions, backchannels, emotion: UNKNOWN. Not named.
- Commercial use, redistribution, attribution: same LDC terms as Switchboard.
- Consent: UNKNOWN.
- Access: signed agreement. Member year 2004.
- Class: `REQUIRES WRITTEN PERMISSION`.
- Scores: language VERIFIED. Naturalness VERIFIED as assigned-topic telephone calls between people who typically do not know each other. Speaker diversity PARTIALLY VERIFIED from the whole-collection gender counts. Turns, overlap, interruption, backchannel, emotion, timestamps UNKNOWN. Audio quality PARTIALLY VERIFIED at 8 kHz. License PARTIALLY VERIFIED.

## AMI Meeting Corpus

- Sources: https://groups.inf.ed.ac.uk/ami/corpus/ and https://groups.inf.ed.ac.uk/ami/corpus/overview.shtml and https://groups.inf.ed.ac.uk/ami/corpus/license.shtml
- Language: English. The overview says mostly non-native speakers.
- Duration: 100 hours.
- Speakers: UNKNOWN on the pages opened.
- Conversations: meetings. About two-thirds are role-play design meetings. The rest are naturally occurring meetings.
- Sample rate: UNKNOWN on the pages opened.
- Channels: close-talking and far-field microphones. A single channel count is UNKNOWN.
- Speaker ids: individual close-talk recordings and per-speaker transcription are described. The id scheme is UNKNOWN.
- Timestamps: word-level timings derived by forced alignment. Dialogue acts are timed spans of words.
- Transcripts: yes, orthographic, per speaker.
- Turns: dialogue acts are named. The tag set is not printed here, so a map onto this project’s four turn ids is not verified.
- Overlap, interruptions, backchannels: UNKNOWN. Not named on these pages.
- Emotion: emotional-state annotation exists and the overview says non-linguistic annotations are more limited than the transcription.
- License: CC BY 4.0. The overview says copy, distribute, and display for any purpose if the AMI project is credited.
- Commercial use: the CC BY 4.0 grant includes commercial use of the copyright the licensor can grant.
- Derivative training: producing adapted material is inside that grant.
- Redistribution: allowed under CC BY 4.0 with attribution and no added restrictions.
- Attribution: credit the AMI project, retain the license notice.
- Consent and privacy: the Creative Commons deed says publicity, privacy, and moral rights may still limit use. Those rights were not separately licensed on the pages opened.
- Access: registration is described as free. Full-size video is a separate cost-of-media request.
- Class: `REQUIRES WRITTEN PERMISSION` for the personality and privacy gap. The copyright license itself is CC BY 4.0.
- Scores: language VERIFIED. Naturalness PARTIALLY VERIFIED. Speaker diversity UNKNOWN. Turns VERIFIED as dialogue acts. Overlap, interruption, backchannel UNKNOWN. Emotion PARTIALLY VERIFIED. Timestamps VERIFIED at word level. Audio quality PARTIALLY VERIFIED because close-talk and far-field exist and the rate is UNKNOWN. License PARTIALLY VERIFIED.

## NOTSOFAR-1 recorded meetings

- Sources: https://github.com/microsoft/NOTSOFAR1-Challenge/ and https://www.chimechallenge.org/challenges/chime8/task2/data and the maintainer reply at https://huggingface.co/datasets/microsoft/NOTSOFAR/discussions/1
- Language: English, stated on the CHiME-8 task page.
- Duration: the GitHub release describes 237 meetings averaging 6 minutes. The CHiME challenge table is a different split accounting, with per-track hours. Those challenge hours are not added to the 237-meeting figure.
- Speakers: 35 unique speakers on the GitHub release description. Meetings have 4–8 attendees.
- Rooms: 30 conference rooms on that description.
- Sample rate: UNKNOWN on the pages used.
- Channels: several devices per meeting, including close-talk microphones named on the CHiME page. One channel count for a training row is UNKNOWN.
- Speaker ids: participant identities are discussed for split disjointness. The id format is UNKNOWN.
- Timestamps: ground truth is provided for the named eval releases. The field list was not opened. Timestamp quality UNKNOWN beyond “ground truth exists.”
- Transcripts: UNKNOWN as a verbatim transcript. Speech activity ground truth is described.
- Turns: metadata hashtag `#TurnsNoOverlap`.
- Overlap: metadata hashtag `#DebateOverlaps`.
- Interruptions: UNKNOWN. Not named.
- Backchannels: `#YesOkHmm` describes frequent short utterances such as “Yes”, “Hmm”, “OK”, and “Uhh” spoken in overlap. That is not a backchannel label set.
- Emotion: UNKNOWN.
- License: the GitHub data-license section says CC BY 4.0. The CHiME page still contains an older sentence limiting use to the challenge. The dataset maintainer wrote on 2026-04-17 that the challenge-only limit was removed and the license is CC BY 4.0.
- Commercial use: CC BY 4.0, as stated by the publisher after that correction.
- Redistribution and attribution: use, share, and adapt with credit.
- Consent: a participant consent document was not fetched. UNKNOWN.
- Class: `ACCEPTABLE FOR COMMERCIAL MODEL TRAINING` on the publisher’s CC BY 4.0 statement. This project still does not accept it.
- Scores: language VERIFIED. Naturalness VERIFIED as recorded meetings. Speaker diversity PARTIALLY VERIFIED at 35 speakers. Turns PARTIALLY VERIFIED. Overlap VERIFIED as a scenario tag. Interruption UNKNOWN. Backchannel PARTIALLY VERIFIED. Timestamps PARTIALLY VERIFIED. Audio quality PARTIALLY VERIFIED. License VERIFIED as CC BY 4.0, with the older challenge sentence contradicted by the maintainer.

## IndicVoices

- Card: https://huggingface.co/datasets/ai4bharat/IndicVoices
- Paper: https://arxiv.org/html/2403.01926
- The card and the paper describe different collection sizes. Both are cited. They are not merged into one Hindi hour count.
- Card, including the 23 December 2025 update: 23.7K hours, 8% read, 76% extempore, 15% conversational, 51K speakers, 22 languages, 11.2K hours transcribed. License sentence: CC BY 4.0.
- Paper snapshot: 7,348 hours, 9% read, 74% extempore, 17% conversational, 16,237 speakers, 1,639 hours transcribed. Hindi train in that table is 65 hours and 287 speakers. The paper does not say those 65 hours are only conversation.
- Current Hindi-only conversational hours: UNKNOWN.
- Hinglish as a labelled language: NOT AVAILABLE on these pages.
- Sample rate: the paper says the mobile app records one participant at 44.1 kHz, and two-party calls use an 8 kHz telephone bridge. The card does not restate the rate.
- Channels: one app recording, or a bridged telephone call. A stored channel count is UNKNOWN.
- Speaker ids: speaker counts are published. Per-file id fields were not opened. UNKNOWN.
- Timestamps: the paper describes segmentation. Frame-level timestamps UNKNOWN.
- Transcripts: a transcribed subset exists. Guidelines distinguish spoken and textbook forms.
- Turns, overlap, interruptions, backchannels: UNKNOWN. Not named.
- Emotion: UNKNOWN.
- License: CC BY 4.0 on the card and in the paper, which also says commercial usage is allowed. Tools are described as MIT. That MIT line is not the audio license.
- Consent: the paper says an institute ethics committee approved the protocol, participants signed a consent form, and registration details are not shared with third parties. The form’s full grant was not fetched.
- Access: the card requires a Hugging Face token. Geographic restriction: UNKNOWN.
- Class: `REQUIRES WRITTEN PERMISSION` until a reviewer reconciles the consent text with CC BY 4.0.
- Scores: language PARTIALLY VERIFIED. Naturalness PARTIALLY VERIFIED. Speaker diversity VERIFIED at collection scale, UNKNOWN for Hindi conversation. Turns, overlap, interruption, backchannel, emotion UNKNOWN. Timestamps PARTIALLY VERIFIED. Audio quality PARTIALLY VERIFIED because the conversation path is 8 kHz in the paper. License PARTIALLY VERIFIED.

## Project Vaani

- Source: https://vaani.iisc.ac.in/
- Data-access page: https://vaani.iisc.ac.in/dataset/Version1
- Headline counters on the homepage: 31,278.37 hours, 156,208 speakers, 105 languages, 2,122.21 transcribed hours, 165 districts, 31 states and union territories, 288,402 images, 22,239,521 files.
- Hindi hours are listed inside a per-state table. This note does not publish a summed Hindi total because the headline counters are not Hindi-only.
- Hinglish: not named.
- Sample rate, channel count, per-file speaker ids, timestamps, turn labels, overlap, interruption, backchannel, emotion: UNKNOWN. Two-speaker conversation is not described on the pages opened.
- License: the homepage says CC BY 4.0 and that any startup may use the data.
- Consent: UNKNOWN on the pages opened.
- Access: the site offers download parts. A Hugging Face copy asks for a token. That token wall is not a second license.
- Class: `ACCEPTABLE FOR COMMERCIAL MODEL TRAINING` on the publisher’s copyright statement. Not suitable as a duplex conversation set. Not accepted.
- Scores: language PARTIALLY VERIFIED. Conversation NOT AVAILABLE. Speaker diversity VERIFIED at 156,208 speakers for the whole collection. Turns, overlap, interruption, backchannel NOT AVAILABLE. Timestamps and audio quality UNKNOWN. License VERIFIED as the publisher’s CC BY 4.0 statement.

## GramVaani, OpenSLR 118

- Source: https://www.openslr.org/resources/118/info.txt
- Name on the file: 1111 Hours Hindi ASR Challenge.
- Files named: 100 hours train with transcripts and metadata, 5 hours dev, 3 hours eval, plus five parts described as 1000 hours of speech-only data, and a metadata archive.
- Speakers, sample rate, channels, conversations, timestamps, turns, overlap, interruptions, backchannels, emotion: UNKNOWN. Not in that file.
- License sentence: academic use is free. Commercial use requires permission from contact@gramvaani.org.
- Class: `REQUIRES WRITTEN PERMISSION`.
- Scores: language VERIFIED. Everything duplex-related UNKNOWN. License VERIFIED as an academic grant plus a commercial-permission requirement.

## MUCS 2021 Hindi-English, OpenSLR 104

- Source: https://www.openslr.org/104/
- Language: Hindi-English and Bengali-English code-switching from spoken technical tutorials.
- Duration: Hindi-English train 89.86 hours, test 5.18 hours. Bengali-English train 46.11 hours, test 7.02 hours.
- Speakers and channel count: UNKNOWN.
- Sample rate: 16 kHz, 16-bit.
- Timestamps: a segments file provides sentence timestamps.
- Transcripts: yes.
- Turns, overlap, interruptions, backchannels, emotion: not described. NOT AVAILABLE as conversation labels.
- License: CC BY-SA 4.0.
- Commercial use of the files is inside CC BY-SA. Whether a trained model must be shared under the same terms is not stated.
- Class: `NOT SUITABLE` for this duplex target. The speech is lecture audio.
- Scores: language VERIFIED for code-switched lectures. Conversation NOT AVAILABLE. Timestamps VERIFIED at sentence level. Audio quality PARTIALLY VERIFIED at 16 kHz. License PARTIALLY VERIFIED.

## Common Voice Scripted Speech 27.0

Hindi page: https://mozilladatacollective.com/datasets/cmu5vlext009to107ev1s9lk8

- Read speech. Release date on the page: 2026-09-17.
- 19,061 clips, 26.74 recorded hours, 15.71 validated hours, 485 speakers, 42,170 sentences.
- Format: MP3. Sample rate and channel count: UNKNOWN.
- Speaker field: hashed client id on the English datasheet’s field list. The Hindi page describes speakers. Exact Hindi column list was not fully repeated. Speaker ids: PARTIALLY VERIFIED.
- Transcripts: the sentence that was read.
- Timestamps inside a clip: UNKNOWN.
- Turns, overlap, interruptions, backchannels, emotion: NOT AVAILABLE.
- License: CC0-1.0. Forbidden usage on the page: do not identify speakers, and do not re-host or re-share the dataset.
- Terms context: https://commonvoice.mozilla.org/terms/en.html and https://community.mozilladatacollective.com/faq-why-cant-i-re-host-or-share-common-voice-datasets-that-i-download-from-mdc/
- Class: `LICENSE UNCLEAR` until the CC0 dedication and the platform prohibitions are reviewed together.

English page: https://mozilladatacollective.com/datasets/cmu5jplf300nwmh07iqvk9leo

- Read speech. Same release date and the same CC0-1.0 plus the same two prohibitions.
- 2,591,456 clips, 3,795.9 recorded hours, 2,826.8 validated hours, 100,546 speakers.
- Archive size on the page: 88.43 GB. MP3.
- Sample rate and channels: UNKNOWN.
- Splits are listed for validated clips. They are not speaker-disjointness proof for this project.
- Class: `LICENSE UNCLEAR` for the same reason. Not conversational.

## LibriSpeech

- Sources: https://www.openslr.org/12/ and https://www.openslr.org/resources/12/info.txt and https://www.openslr.org/resources/12/about.html
- Approximately 1,000 hours of 16 kHz read English speech from LibriVox audiobooks, segmented and aligned.
- License on the OpenSLR page and info.txt: CC BY 4.0.
- Speaker count, utterance count, and channel count: UNKNOWN on those three pages. They were not taken from a secondary wiki.
- Transcripts and alignments: yes, as described by “segmented and aligned.”
- Conversation, turns, overlap, interruptions, backchannels, emotion: NOT AVAILABLE.
- Class: `ACCEPTABLE FOR COMMERCIAL MODEL TRAINING` for the corpus license. Read speech only. Not accepted.

## FLEURS

- Source: https://huggingface.co/datasets/google/fleurs
- Speech recordings of parallel read sentences. The card says the focus is read speech. Hindi and English are in the published language lists.
- Training supervision: “around 10 hours” per the card’s training-set sentence. Exact Hindi and English hours: UNKNOWN.
- Speaker counts: UNKNOWN. Train speakers differ from dev and test speakers.
- Sample rate: 16,000 Hz in the published example.
- Channels: UNKNOWN.
- Transcripts: yes.
- Conversation and duplex labels: NOT AVAILABLE.
- License sentence: “All datasets are licensed under the Creative Commons license (CC-BY).” Version: UNKNOWN.
- Class: `LICENSE UNCLEAR` until the version is identified. Not accepted.

## IEMOCAP

- Sources: https://sail.usc.edu/iemocap/iemocap_release.htm and https://sail.usc.edu/iemocap/ and https://sail.usc.edu/iemocap/Data_Release_Form_IEMOCAP.pdf and https://sail.usc.edu/iemocap/release_form.php
- Approximately 12 hours. 10 actors. Scripted and improvised dyads.
- Language: UNKNOWN on those pages.
- Sample rate and channels: the release says audio of both interlocutors. Rate and channel count UNKNOWN.
- Transcripts and word, phone, and syllable alignments: yes.
- Emotion: categorical and dimensional labels from multiple annotators.
- Turns, overlap, interruptions, backchannels: UNKNOWN.
- License: internal research only. No commercial use of the data or derivatives. No redistribution without permission. Academic email only. The site says it is not shared for commercial purposes because of participant privacy.
- Class: `NON-COMMERCIAL ONLY`. Not accepted.

## Categories with no verified candidate

- Natural Hinglish conversation: no publisher page in this pass named a two-speaker Hinglish conversation set with a readable license. MUCS is code-switched lecture speech, not that set.
- A dedicated backchannel corpus: not opened. Switchboard’s dialog-act tag list was not printed, so backchannels stay UNKNOWN there.
- Simulated overlap built from read speech: not opened. It is not scored and it is not a substitute for natural overlap.

## Shortlist

Pending approval only.

1. NOTSOFAR-1 is the only fetched set whose publisher metadata names overlap and short overlapping utterances, under a stated CC BY 4.0. It is English, small, and has no Hindi.
2. AMI is the English meeting set with dialogue acts and word times. Privacy and publicity remain uncleared. The sample rate was not on the pages opened.
3. IndicVoices is the Hindi spontaneous and two-party telephone candidate. Current Hindi conversation hours, duplex labels, and the consent grant are unresolved. The conversation channel in the paper is 8 kHz.
4. Switchboard, with its dialog-act layer, is the English telephone turn-taking candidate. Fisher is the larger English telephone candidate. Both need an LDC agreement, and commercial use needs for-profit membership.
5. LibriSpeech and Common Voice are pronunciation supplements. FLEURS is the same kind of data once its CC BY version is known. None of them is conversation.
6. GramVaani is Hindi audio that cannot be used commercially without a letter.
7. Vaani is large and CC BY 4.0, and it is not documented here as dialogue.
8. MUCS and IEMOCAP are not candidates for this product. MUCS is lectures. IEMOCAP forbids commercial use.

## Gate

`microduplex/training_gate.py` returns `DENY`. Downloads stay disabled. This report does not change consent, recruitment, or training authorization.
