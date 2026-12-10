# MD-031 candidate due diligence

Research date: 2026-12-10. No audio was downloaded. No Hugging Face token was used. No publisher was contacted.

A status of `VERIFIED` means the cited official page states the fact. It does not mean this project accepts the dataset.

## NOTSOFAR-1

Sources opened:

- https://github.com/microsoft/NOTSOFAR1-Challenge/ README, fetched as raw text
- https://www.chimechallenge.org/challenges/chime8/task2/data
- https://arxiv.org/html/2401.08887
- The public Hugging Face card was not opened with a token. A search snippet of https://huggingface.co/datasets/microsoft/NOTSOFAR is not used as a count.

### License conflict

The GitHub README says the data in that repository are under CC BY 4.0 and may be used, shared, and adapted with credit: https://github.com/microsoft/NOTSOFAR1-Challenge/

The CHiME data page, read on this date, still says the public data are licensed only for the challenge and are not yet available for academic or commercial use: https://www.chimechallenge.org/challenges/chime8/task2/data

MD-030 recorded a maintainer reply of 2026-04-17 on the Hugging Face discussion saying the challenge-only limit had been removed. That reply is a publisher comment. It does not erase the sentence that is still on the CHiME page. Commercial training rights are `PARTIALLY VERIFIED`. Derivative model weights are not mentioned in either license sentence, so derivative-weight rights are `UNKNOWN`. CC BY 4.0, where it applies, covers adapted material of the licensed data. That sentence is not a statement that a trained network is licensed.

Attribution, if the GitHub text controls, is credit. Redistribution of the data would follow CC BY 4.0. The CHiME sentence, if it still controls, allows neither. Participant consent, privacy, publicity, personality, and biometric rights were not in the pages opened. Those are `UNKNOWN`. Aliases are not legal names: the data page says participants use first-name aliases that are not their real names.

### Audio and labels

The GitHub open-research description says 237 meetings, about 6 minutes each, 30 rooms, 4 to 8 attendees, and 35 unique speakers. The paper describes about 315 meetings and separates device-hours from meetings: about 170 hours of single-channel device audio and 130 hours of multi-channel device audio across devices, not 300 hours of distinct conversation. Eval-small on GitHub is 80 meetings and 16 hours per track. Those figures must not be added together.

The CHiME page says meetings are role-played. `#NaturalMeeting` means a meeting with no special instructions. It does not mean an unscripted workplace recording. The paper says most meetings are semi-professional role-play and some are non-work topics. Natural conversation is `PARTIALLY VERIFIED`.

`devices.json` documents one mono close-talk file per head-mounted microphone, and `ParticipantAliasToCtDevice` maps an alias to that file. The same alias is used across meetings. Far-field devices are separate, including 7-channel arrays. The page does not state the sample rate. Sample rate is `UNKNOWN`.

`gt_transcription.json` has `speaker_id`, `ct_wav_file_name`, `start_time`, `end_time`, `text`, and `word_timing`. The published sample transcript has overlapping intervals, including “Mm-hmm.” and “Yeah.” inside another speaker’s turn. Those words are transcript text. They are not a backchannel class. `#YesOkHmm` and `#DebateOverlaps` are meeting-level hashtags. `#TurnsNoOverlap` is also a meeting-level hashtag. `<ST/>` means sentence truncation. None of these is an interruption event with an interrupted span and an incoming span.

Overlap labels are `PARTIALLY VERIFIED`: the times can show simultaneous speech, and a hashtag names meetings where overlap is frequent. There is no frame-level overlap field. Interruption labels are `NOT AVAILABLE`. Backchannel labels are `NOT AVAILABLE`. Turn-taking labels are `PARTIALLY VERIFIED` only as the `#TurnsNoOverlap` tag and as timed speaker turns. They are not this project's four turn ids.

Language is English. Participants are described as native or near-native English speakers. Hindi and Hinglish are `NOT AVAILABLE`.

Close-talk files are training-set material. The page says they were initially withheld from development and evaluation. A training row that needs both sides must use the released close-talk set, not a far-field mix, and must keep the shared `start_time` clock.

### Why it stays blocked

Gate A fails while the CHiME page and the GitHub license disagree, and while trained weights are unaddressed. Gate B fails because no consent or privacy document was found. Gate C fails for interruption and backchannel classes, and for the unpublished sample rate. Gate E fails because nobody has accepted the dataset.

Phase, if a later review clears the license: Phase 2 and Phase 4 for English only, after a written rule for deriving overlap from timestamps. Not Phase 1 pronunciation, and not Hinglish.

## IndicVoices

Sources opened:

- https://huggingface.co/datasets/ai4bharat/IndicVoices card text already recorded in MD-030 and not re-downloaded
- https://arxiv.org/html/2403.01926
- https://arxiv.org/html/2403.01926v1 appendix text

The signed consent form was not found as its own document. The paper prints participant instructions. That is not the signed form.

### License and consent

The dataset card says CC BY 4.0. The paper says the dataset will be released under CC BY 4.0, allowing commercial usage, and that tools are MIT. The MIT line is not the audio license.

Appendix instructions say: “Your data will be utilized for both commercial and non-commercial purposes to enhance speech technology for your language.” They also say registration details are not shared with third parties and that the person should sign a consent form. The full form, a withdrawal clause, a retention period, and a statement about a model that has already been trained were not in that appendix. Biometric and personality rights are `UNKNOWN`.

Commercial training is `PARTIALLY VERIFIED` from the card, the paper, and that instruction paragraph. It is not a project acceptance. Derivative weights are `UNKNOWN`. Attribution under CC BY 4.0 is credit, a license link, and a change notice. Geographic limits are `UNKNOWN`. Access to the card’s files requires a Hugging Face token. This pass did not use one.

The card’s December 2025 figures and the paper’s figures are different snapshots. The card: 23.7K hours, 8% read, 76% extempore, 15% conversational, 51K speakers, 22 languages, 11.2K hours transcribed. The paper: 7,348 hours, 9% read, 74% extempore, 17% conversational, 16,237 speakers, 1,639 hours transcribed. Hindi in the paper’s train table is 65 hours and 287 speakers. The paper does not split those 65 hours into read, extempore, and conversation. Current Hindi-only hours, Hindi read hours, Hindi extempore hours, and Hindi conversational hours are `UNKNOWN`. They are not estimated here.

### Audio

The paper says the app records one person at 44.1 kHz, and two-party role-play uses an 8 kHz telephone bridge: one call, and “recorded their conversation.” It does not say the bridge stored two synchronized channels. Separate speaker channels are `UNKNOWN`. Speaker and conversation identifiers inside the released files were not opened. Transcripts exist for a subset. Turn, overlap, interruption, and backchannel labels are not named. Hinglish is not a language label. The paper’s colloquial-versus-textbook transcription choice is not a Hinglish mark.

### Why it stays blocked

The published evidence supports Hindi speech coverage and some two-party telephone collection. It does not support a count of Hindi conversational hours, separate duplex channels, or duplex labels. Gate A is incomplete. Gate B is incomplete because the signed form and withdrawal terms are missing. Gate C fails for channel separation and labels. Gate D fails for Hinglish and for full-duplex labels. This is a possible later Phase 1 or Phase 2 Hindi source only after those gaps are closed. It is not acceptance-ready.

## AMI Meeting Corpus

Sources opened:

- https://groups.inf.ed.ac.uk/ami/corpus/
- https://groups.inf.ed.ac.uk/ami/corpus/overview.shtml
- https://groups.inf.ed.ac.uk/ami/corpus/license.shtml
- https://groups.inf.ed.ac.uk/ami/corpus/signals.shtml
- https://groups.inf.ed.ac.uk/ami/corpus/annotation.shtml
- https://groups.inf.ed.ac.uk/ami/corpus/Guidelines/dialogue_acts_manual_1.0.pdf
- https://groups.inf.ed.ac.uk/ami/corpus/Guidelines/speech-transcription-manual.v1.2.pdf

### License

The license page releases the corpus and annotations under CC BY 4.0. The overview says users may copy, distribute, and display the data for any purpose if the AMI project is credited. That is a copyright grant. The Creative Commons deed, linked from that license, says publicity, privacy, and moral rights may still limit use. No participant consent form was opened. The copyright permission to copy and adapt is stated. Commercial training rights in the acceptance matrix stay `PARTIALLY VERIFIED`, because that grant does not cover privacy or publicity and does not by itself clear a speech model. Consent, privacy, publicity, personality, and biometric coverage are `UNKNOWN`. Derivative network weights are `UNKNOWN`. A separate legal permission is still required before this project can treat the copyright license as enough for a commercial speech model.

### Audio and labels

The corpus is 100 hours of English meetings. Around two-thirds are role-play design meetings. The rest are naturally occurring meetings. An exact natural-hour total is not printed. Speakers in the signals page are identified, for example `FEE005`, with a role and a channel. A single published count of unique speakers was not extracted. Speaker identity is `VERIFIED` as an id scheme. The total is `UNKNOWN`.

Audio was downsampled from 48 kHz to 16 kHz and released as WAV, described as 24 files per meeting, one per channel. Close-talk, lapel, and array microphones exist. The transcription manual tells the transcriber to load a mixed headset file and the individual headset or lapel files. Channels are separate and the overview says signals share a timeline. Word-level times come from forced alignment. Transcripts are orthographic and per speaker.

The dialogue-act manual defines `BACKCHANNEL` as a short background response, with examples such as “uh huh” and “mm-hmm”, that does not stop the other speaker. The same manual says “yeah” and “okay” can instead be an assessment, a stall, or another act, and that the coder must use context and intonation. The annotation page also lists backchannels such as “um” and “uh-huh” inside a non-intentional group, plus floor-holding tags. Those classes are not this project's `silence`, `backchannel`, `hold`, and `take_floor` ids. No automatic map is made.

The transcription guideline’s abstract says transcripts contain overlaps, interrupted words, restarts, backchannels, and nonverbal events. This pass did not find a separate overlap-event schema. Overlap and interruption are `PARTIALLY VERIFIED` as transcription content, not as training fields. Emotion annotations exist and the overview says they cover a more limited subset than the transcription.

Hindi and Hinglish are `NOT AVAILABLE`.

### Why it stays blocked

AMI can support English meeting audio, per-speaker channels, word times, and a real backchannel class that still needs a reviewed crosswalk. Role-play is the majority. Gate B fails. Gate C fails until the overlap markup is identified and the turn crosswalk is written. Gate E fails. If those are later cleared, the fit is Phase 2 and Phase 3 for English, with Phase 4 only for the overlap markup that is actually in the files.

## Switchboard-1 Release 2

Sources opened:

- https://catalog.ldc.upenn.edu/LDC97S62
- https://catalog.ldc.upenn.edu/license/ldc-non-members-agreement.pdf
- https://www.ldc.upenn.edu/data-management/using/licensing
- https://web.stanford.edu/~jurafsky/manual.august1.html the SWBD-DAMSL coders manual, Draft 13, which the annotation project published

The catalog fee was not printed on the page text retrieved here. Cost is `UNKNOWN`. No price from a third-party site is used.

### License

LDC97S62 uses the LDC User Agreement for Non-Members. That agreement limits use to noncommercial linguistic education, research, and technology development. If the use produces a commercial product, the user must join as a for-profit member and pay applicable fees before release. The licensing page says not-for-profit members, government members, and non-members cannot use LDC data to develop or test products for commercialization, and cannot use the data in a commercial product. Redistribution outside the research group is prohibited except for limited excerpts in research documents. Attribution is required. The agreement does not say that trained weights may be shipped. Derivative model rights for a commercial product are `NOT AVAILABLE` to a non-member. Research technology development is the non-member grant. Consent and privacy terms for the 1990–1991 speakers were not in these pages. They are `UNKNOWN`.

The catalog says the Switchboard Dialog Act Corpus is in the corpus documentation: 1,155 five-minute conversations, about 205,000 utterances, 1.4 million words, and about 60 basic tags. The coders manual is the definition of those tags. It is not a second audio license. The audio remains under LDC.

### Audio and tags

The catalog states about 260 hours, about 2,400 two-sided calls, 543 speakers (302 male, 241 female), 8 kHz, 2-channel ulaw. Each call records the two subjects on separate channels. The catalog says orthographic transcripts were revised and that corrected word alignments are available at ISIP. It does not say those alignments are inside LDC97S62. Word-level timestamps in the audio release are `UNKNOWN`.

The coders manual’s clustered tags include `b`, Acknowledge (Backchannel), example “Uh-huh.”, and `bh`, Backchannel in question form, example “Is that right?”. The manual says these are utterance tags. It mentions overlap in coder notes. It does not define an overlap label or an interruption label. Overlap labels and interruption labels are `NOT AVAILABLE`. The tags `b` and `bh` are documented backchannels. The acceptance matrix records backchannel labels as `PARTIALLY VERIFIED` because they are utterance tags, not frame spans, and not this project's turn id. Speaker activity can be discussed from the two channels, but a reliable activity track is `UNKNOWN` until the word times are shown to be in the release this project would license.

Hindi and Hinglish are `NOT AVAILABLE`.

### Why it stays blocked

Switchboard is useful for natural English telephone dialogue and for utterance-level backchannels. It is not a full-duplex training source until overlap and interruption are labelled rather than inferred, and it cannot be used for a commercial model under the non-member agreement. Gate A fails for commercial use. Gate B fails. Gate C fails for overlap, interruption, and unconfirmed word times. Phase, after a membership decision and an annotation decision: Phase 2 and Phase 3 for English. Not Phase 4 as the files stand.
