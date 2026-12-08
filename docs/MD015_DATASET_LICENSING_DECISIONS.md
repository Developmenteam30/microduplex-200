# MD-015 dataset licensing decisions

Evidence is the MD-014 register only. No status is raised. No letter has been sent. No file has been downloaded. Decision owner for every row: the organizational project owner and the qualified legal reviewer, after the dataset rights holder answers where a letter is required. Names are blank.

| Corpus | Rights holder on the MD-014 record | Documented licence | Commercial use | Privacy | Two-channel | Language | Annotation gaps | Written permission still required | MD-014 status, unchanged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Switchboard-1 Release 2 | Linguistic Data Consortium | LDC User Agreement for Non-Members | Non-member use is noncommercial. A commercial product needs for-profit membership before release. | Not read as a waiver | Yes, 8 kHz telephone, two channels. Phase 1 needed an alignment repair. | English | Overlap, interruption, and backchannel files were not on the catalog page | Yes, from LDC, before any product use | `LICENCE_REVIEW_REQUIRED` |
| Fisher English Part 1 | Linguistic Data Consortium | LDC User Agreement for Non-Members | Non-members cannot use the data in a commercial product | Not read as a waiver | Yes, 8 kHz, two channels, 984 hours in part 1 | English | Same label gap. Transcripts are a separate catalog item. | Yes, from LDC | `LICENCE_REVIEW_REQUIRED` |
| AMI Meeting Corpus | AMI consortium, Edinburgh distribution pages | CC-BY-4.0 text on the corpus licence page | The page allows sharing and adapted material with attribution. This package does not accept that for the product. | Personality and privacy rights are not licensed | Four headset WAVs at 16 kHz, not a mobile pair | English meetings | Dialog acts are named. Overlap, interruption, and backchannel fields were not found. | A reviewer must accept the personality-rights clause before any use | `LICENCE_REVIEW_REQUIRED` |
| GramVaani / OpenSLR 118 | GramVaani | Academic use stated | Commercial use requires permission from the published contact | Not stated in the info.txt fetched for MD-014 | Channel count not in that file | Hindi | Overlap, interruption, and backchannel not stated. Sample rate not in that file. | Yes, from GramVaani | `RIGHTS_HOLDER_CLARIFICATION_REQUIRED` |
| IndicVoices | AI4Bharat | Dataset card says CC-BY-4.0 | Not accepted from the card alone | Not reviewed as a waiver | Hindi conversational channel count was not stated | 22 languages including Hindi. Hinglish was not named. | Hindi conversational hours and duplex labels were not stated | A reviewer must clear the card text. A third-party hour figure was not used. | `LICENCE_REVIEW_REQUIRED` |
| MUCS 2021 Hindi-English | MUCS challenge / OpenSLR 104 | CC-BY-SA-4.0 | Share-alike effect on a model is unresolved | Not stated | Lectures, not two conversation channels | Hindi-English code-switching in technical lectures | No duplex labels | Not a two-channel candidate. A wrapper that retags the set was not treated as the licence. | `REJECTED` |
| Project Vaani | IISc and ARTPARK | Data-access page says CC-BY-4.0 | The project page says a startup may use the data. This package does not accept that. | Location metadata was not reviewed as a waiver | One speaker answering an image prompt | Many languages. A Hindi-only hour total was not isolated. | No second speaker, no duplex labels | Not a two-channel candidate | `REJECTED` |

## Draft letters, not sent

Each letter below is text for a person to review. This milestone does not send it.

### LDC, for Switchboard and Fisher

To: Linguistic Data Consortium membership office. From: [DECISION REQUIRED]. Date: [DECISION REQUIRED].

We have not downloaded LDC97S62 or LDC2004S13. Please confirm, in writing, whether a non-member may use those two-channel telephone recordings to train a commercial offline companion, or what membership is required before that use. We also need to know whether overlap, interruption, and backchannel annotations are part of the speech release. This request has not been sent.

### GramVaani

To: the contact published in OpenSLR 118 info.txt. From: [DECISION REQUIRED]. Date: [DECISION REQUIRED].

We have not downloaded OpenSLR 118. Please confirm whether commercial training of a Hindi conversational model is permitted, whether the files contain two separate channels, the sample rate, and whether overlap, interruption, or backchannel labels exist. This request has not been sent.

### AMI, IndicVoices, MUCS, Vaani

No clarification letter is queued. AMI, IndicVoices, MUCS, and Vaani stay at the MD-014 status until a named reviewer writes an evidence reference. MUCS and Vaani stay rejected for the two-channel requirement on the evidence already recorded.
