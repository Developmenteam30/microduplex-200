# MD-003A6 open dataset research

Date: 2026-12-02. No audio was downloaded. No training was started. This note is not a legal opinion. A dataset is not accepted until its source and licence evidence clear the separate checker in `microduplex/open_data.py`. That checker does not create a participant consent id and does not change the project hold.

Eight candidates were recorded. Cleared for download: 0. The machine-readable list is `reports/md003a6_dataset_candidates.json`.

## Ranked candidates

| Rank | Dataset | Version read | Speech | Codec | Duplex |
| --- | --- | --- | --- | --- | --- |
| 1 | Common Voice Scripted Speech 27.0 Hindi | `cv-corpus-27.0-2026-09-11` | Read sentences, one speaker per clip | Usable after a format check | No |
| 2 | Common Voice Scripted Speech 27.0 English | same corpus id | Read sentences, one speaker per clip | Only as a small slice | No |
| 3 | IndicVoices | Paper 2024; HF card updated 23 Dec 2025 | Read, extempore, and two-party role-play | Not the first pilot | Evidence is short |
| 4 | Kathbath Hindi | IndicSUPERB README table | Read speech | Blocked on text rights | No |
| 5 | OpenSLR SLR103 Hindi | Files dated 2021-09-15 | Read story sentences | 8 kHz | No |
| 6 | OpenSLR SLR118 GramVaani | 1111 Hours Hindi ASR Challenge | Spontaneous telephone speech | Mixed, mostly 8 kHz | Channels not shown |
| 7 | Shrutilipi Hindi | Paper Table 2 and the HF card | News bulletins | Blocked on broadcaster rights | No |
| 8 | `agarwalayushi/hinglish` | Card read for this audit | Mixed aggregate; cross-talk removed | Not as one corpus | No |

## What each source says

Common Voice Hindi, [Mozilla Data Collective](https://mozilladatacollective.com/datasets/cmu5vlext009to107ev1s9lk8): release 17 September 2026, 26.74 recorded hours, 15.71 validated hours, 485 speakers, 19,061 clips, MP3, 546.57 MB. The page names CC0-1.0. It also says speaker identification is forbidden and re-hosting is forbidden. Average clip about 5.05 seconds. Validated clips are split 4,899 / 2,822 / 3,402 into train / dev / test on that page. The page does not say those splits keep speakers apart.

Common Voice English, [same release family](https://mozilladatacollective.com/datasets/cmu5jplf300nwmh07iqvk9leo): 3,795.9 recorded hours, 2,826.8 validated hours, 100,546 speakers, 88.43 GB, MP3, CC0-1.0, with the same two prohibitions. No subset URL was found.

IndicVoices, [HF card](https://huggingface.co/datasets/ai4bharat/IndicVoices) and [arXiv:2403.01926](https://arxiv.org/html/2403.01926): the card says CC-BY-4.0, 23.7k hours, 11.2k transcribed as of 23 December 2025, 51k speakers, 22 languages, read 8%, extempore 76%, conversational 15%. It does not give a Hindi hour count for that update. Paper Table 6, for the earlier transcribed release, lists Hindi train 65 hours and 287 speakers, test 5 hours and 63 speakers, and valid 1 hour. The paper records single-speaker audio at 44.1 kHz and two-party telephone audio at 8 kHz. Role-play prompts are used. Overlap labels and separate conversation channels were not found.

Kathbath, [IndicSUPERB README](https://github.com/AI4Bharat/indicSUPERB/blob/master/README.md): Hindi 150.2 hours, 58 male and 63 female speakers. The text is read from IndicCorp. The README says AI4Bharat does not own that text and then applies CC0 to the packaging. The [HF card tag](https://huggingface.co/datasets/ai4bharat/Kathbath) says cc-by-4.0. Those statements are not the same grant.

OpenSLR 103, [catalogue](https://openslr.org/103/) and [info.txt](https://openslr.org/resources/103/info.txt): Hindi train 95.05 hours, 59 speakers, 4,506 sentences; test 5.55 hours, 19 speakers who do not appear in train, 386 sentences. Sentences come from Hindi stories and do not overlap the train sentences. Audio is 8 kHz, 16-bit. The info file points at Open Use of Data Agreement 1.0, id `f1f352a6-243f-4905-8e00-389edbca9e83`. The copy read for this audit says the provider does not warrant that it has any rights in the data.

OpenSLR 118, [catalogue](https://www.openslr.org/118/) and [info.txt](https://www.openslr.org/resources/118/info.txt): spontaneous telephone Hindi. Files are named 100 h labelled train, 5 h development, 3 h eval, and about 1,000 h unlabelled. The prose also says about 105 labelled hours. MP3, mixed rates, 8 kHz is the majority. Academic use is stated. Commercial use needs permission from contact@gramvaani.org. Speaker count was not on the page.

Shrutilipi, [HF card](https://huggingface.co/datasets/ai4bharat/Shrutilipi) and [arXiv:2208.12666](https://arxiv.org/abs/2208.12666): the card says CC-BY-4.0 and more than 6,400 hours mined from All India Radio. Paper Table 2 lists 1.62k Hindi hours and 1.10M sentences. The HF Hindi config lists 734,675 examples and does not state hours. The paper converts 44 kHz MP3 bulletins to 16 kHz mono WAV. No All India Radio licence was found. A CC-BY tag from the miners does not show that the broadcaster gave those rights.

`agarwalayushi/hinglish`, [HF card](https://huggingface.co/datasets/agarwalayushi/hinglish): 815,171 clips, 2,264+ estimated hours, 6,304 speakers, WAV at native rates, wrapper CC-BY-4.0. The card lists 14 inputs. Several are marked “See source”. It includes Common Voice 17 Hindi, not 27.0, and Kathbath. It says cross-talk was removed. The card also says each constituent dataset keeps its own licence.

## Pilot

The pilot is not authorized.

If a later decision clears a download, the first file to consider is Common Voice 27 Hindi. It is the smallest verified archive, it is read speech, and the licence page was found. English Common Voice is the matching language source, but the only verified file is 88.43 GB, so it stays deferred until a subset can be named. No Hinglish candidate cleared upstream review, so a 30 / 30 / 30 minute balance cannot be claimed.

After any later download, each speaker goes in only one of train, validation, and test. The published Common Voice split is not treated as speaker-independent until that check is run. MP3 would still have to be inspected for sample rate before a 24 kHz codec experiment. Re-hosting is forbidden by the Common Voice page, so audio would stay outside git.

None of the verified sets is full-duplex supervision. IndicVoices is the only set with described two-party speech, and its conversation channel is 8 kHz without overlap labels in the sections reviewed.
