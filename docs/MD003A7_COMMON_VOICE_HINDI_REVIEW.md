# MD-003A7 Common Voice Hindi review

Decision: **LEGAL_CLARIFICATION_REQUIRED**.

The Hindi archive was not downloaded, not accepted, and not used for training. This page is not legal advice and it is not an approval. The download gate stays closed.

## Release that was read

The page is [Common Voice Scripted Speech 27.0 - Hindi](https://mozilladatacollective.com/datasets/cmu5vlext009to107ev1s9lk8). It names corpus `cv-corpus-27.0-2026-09-11`, release date 17 September 2026, file `common-voice-scripted-speech-27-0-hindi-25c8439c.tar.gz`, reported size 546.57 MB, and format MP3. No direct file URL and no checksum were on the text retrieved. The archive was not fetched, so its integrity and sample rate are unverified.

The datasheet reports 19,061 clips, 26.74 recorded hours, 15.71 validated hours, and 485 speakers. Clip rows include `client_id` (a hashed UUID), `path`, `sentence`, `sentence_id`, `locale`, vote counts, and optional age, gender, accent, and variant. The locale for this sheet is Hindi. Five displayed sentences are Devanagari. Validated clips are counted as 4,899 train, 2,822 dev, and 3,402 test. The page does not say those splits keep one `client_id` out of the other splits.

## What CC0 says

The [CC0 1.0 legal code](https://creativecommons.org/publicdomain/zero/1.0/legalcode) is the licence named on the release page. Section 2 waives the affirmer's copyright and related rights, to the greatest extent permitted by applicable law and not in contravention of it, for any purpose, including commercial purposes. Section 3 is a licence fallback with the same commercial scope if the waiver fails. Section 4(a) leaves trademark and patent rights in place. Section 4(b) gives no warranty. Section 4(c) says the affirmer does not clear other people's rights and does not obtain consents required for a use.

A CC0 badge therefore does not answer privacy, publicity, or third-party text rights, and it does not say that every later platform sentence is void.

## What Mozilla adds

The release page says restrictions are "None provided" and then, under forbidden usage, says it is forbidden to determine the identity of speakers and forbidden to re-host or re-share the dataset. The licence paragraph says that by downloading the data you agree not to determine the identity of speakers. Intended use is named as ASR training and evaluation, computer-aided language learning, and language or heritage revitalisation. The page does not say that list is exclusive.

The [Common Voice Legal Terms](https://commonvoice.mozilla.org/en/terms), effective 31 October 2025, say the dataset is available under CC0 and that Mozilla has waived copyrights to the extent it can. They then say Mozilla asks that people not post, distribute, or mirror a Common Voice dataset, in whole or in part, and that access go through Mozilla Data Collective. "We ask" is not the same wording as the release page's "forbidden".

The [Mozilla Data Collective FAQ of 6 October 2025](https://community.mozilladatacollective.com/faq-why-cant-i-re-host-or-share-common-voice-datasets-that-i-download-from-mdc/) says CC0 remains the licence for computational use, while not allowing mirroring is a platform term. It does not define computational use, and it does not mention codec training, distillation, or selling a model.

## Question by question

| Question | Result |
| --- | --- |
| Machine-learning training | Unresolved. CC0's stated purpose includes building on a work. The FAQ points computational use at CC0. Neither source names this codec experiment. |
| Commercial model development | Unresolved. CC0 section 2 names commercial purposes. The release page does not repeat that permission, and section 4(c) leaves other rights uncleared. |
| Commercial distribution of weights | Unresolved. No source says whether a trained weight file is a copy of the dataset or a separate result. |
| Hashed `client_id` kept only for splits | Unresolved. The field is supplied as a hashed UUID, which can separate accounts. The download promise forbids determining identity. No source says which of those two readings wins. |
| Speaker identification or re-identification | The download page prohibits attempting to determine identity. |
| Local processing without redistribution | Unresolved. The FAQ separates computational use from mirroring, but it is not the licence and it does not define local conversion. |
| Re-hosting, redistribution, or sharing the recordings | The download page prohibits re-hosting and re-sharing. The terms use "we ask". Which sentence binds a downloader is unresolved. |
| Processed recordings | Unresolved. A converted WAV is not discussed. It is not treated as cleared to pass on. |
| Terms that supplement CC0 | Yes, the download page states identity and re-host limits. Whether those limits legally override CC0 is the open question, so they are not ignored and they are not treated as a settled override. |

## Uses

Codec reconstruction, multilingual evaluation, student distillation, commercial deployment, redistribution of weights, and redistribution of processed audio are all **not cleared**. This file is Hindi only, so it cannot by itself support a multilingual claim. It is read speech, one clip at a time, and it is not conversational duplex material.

## Pipeline

`microduplex.speech_qc.analyze_wav` reads a WAV, requires linear 16-bit PCM, and the speech check requires 24,000 Hz. An MP3 archive cannot pass that check as shipped. Whether converting it to 24 kHz WAV is permitted is one of the unresolved questions above. Conversion was not performed.

## What remains unresolved

- The force of the download-page prohibitions next to CC0 and next to the terms' "we ask".
- Whether codec training and commercial weights are computational use.
- Whether a split built from `client_id` is identity determination.
- Whether a local 24 kHz WAV may be kept or given to anyone else.
- Third-party rights in the sentences. The sheet says 99.5% came from the sentence collector. CC0 section 4(c) does not clear other people's copyright.
- Sample rate, checksum, and file integrity.

Until those points are answered from an authoritative source, the decision stays **LEGAL_CLARIFICATION_REQUIRED** and the download stays unauthorized. Machine-readable copy: `reports/md003a7_common_voice_hindi.json`.
