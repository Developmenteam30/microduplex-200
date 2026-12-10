# Dataset licensing matrix

No row is accepted. The training gate remains `DENY`. License class is the publisher text read for this pass. It is not a project approval.

Classes:

- `ACCEPTABLE FOR COMMERCIAL MODEL TRAINING` means the publisher text grants commercial use, usually with attribution. Privacy or consent can still block this project.
- `RESEARCH ONLY` means the text limits use to noncommercial research.
- `NON-COMMERCIAL ONLY` means commercial use is forbidden.
- `REQUIRES WRITTEN PERMISSION` means the publisher asks for a grant, membership, or a signed agreement before the intended use.
- `LICENSE UNCLEAR` means the texts conflict or omit the version or the effect on a trained model.
- `NOT SUITABLE` means the release is the wrong kind of speech for the duplex target, or the rights text does not support that use.

Scores use only `VERIFIED`, `PARTIALLY VERIFIED`, `NOT AVAILABLE`, or `UNKNOWN`.

| Dataset | License class | Language | Conversation | Turns | Overlap | Interruption | Backchannel | License fit | Duplex use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Switchboard-1 Release 2, LDC97S62 | REQUIRES WRITTEN PERMISSION | VERIFIED English | VERIFIED telephone calls | PARTIALLY VERIFIED via the dialog-act layer named on the catalog page | UNKNOWN | UNKNOWN | UNKNOWN | Non-member agreement is noncommercial. A commercial product needs for-profit membership. | Pending LDC grant. Not accepted. |
| Fisher English Part 1 Speech, LDC2004S13 | REQUIRES WRITTEN PERMISSION | VERIFIED English | VERIFIED telephone calls | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | Same LDC non-member terms. Transcripts are LDC2004T19, a separate item. | Pending LDC grant. Not accepted. |
| AMI Meeting Corpus | REQUIRES WRITTEN PERMISSION | VERIFIED English | PARTIALLY VERIFIED. About one third natural meetings, the rest role-play. | VERIFIED dialogue acts | UNKNOWN | UNKNOWN | UNKNOWN | Copyright license is CC BY 4.0. The CC deed says privacy, publicity, and moral rights may still limit use. | Pending a personality-rights review. Not accepted. |
| NOTSOFAR-1 recorded meetings | ACCEPTABLE FOR COMMERCIAL MODEL TRAINING | VERIFIED English | VERIFIED meetings | PARTIALLY VERIFIED. One metadata tag is turns without overlap. | VERIFIED as a named scenario tag | UNKNOWN | PARTIALLY VERIFIED. Short utterances such as “yes” and “hmm” are described in overlap, not as a backchannel tag set. | GitHub states CC BY 4.0. A separate participant-consent document was not fetched. | Strongest overlap evidence in this pass. Not accepted. |
| IndicVoices | REQUIRES WRITTEN PERMISSION | PARTIALLY VERIFIED. 22 languages including Hindi. Hinglish is not named. | PARTIALLY VERIFIED. The card says 15% conversational. The paper describes a two-party telephone bridge. | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | Card and paper say CC BY 4.0 and commercial use. The paper’s consent text still needs a legal reading against that license. | Hindi conversation candidate. Not accepted. |
| Project Vaani | ACCEPTABLE FOR COMMERCIAL MODEL TRAINING | PARTIALLY VERIFIED. Homepage lists many languages, including Hindi hours by state. Hinglish is not named. | NOT AVAILABLE on the pages opened. Two-speaker turns are not described. | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | Homepage says CC BY 4.0 and that a startup may use the data. | Pronunciation or coverage only if a reviewer later accepts it. Not a duplex set. Not accepted. |
| GramVaani, OpenSLR 118 | REQUIRES WRITTEN PERMISSION | VERIFIED Hindi | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | Academic use is stated. Commercial use requires contact@gramvaani.org. | Not accepted. |
| MUCS 2021 Hindi-English, OpenSLR 104 | NOT SUITABLE | VERIFIED Hindi-English code-switching in technical lectures | NOT AVAILABLE. Lectures, not conversations. | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | License name is CC BY-SA 4.0. The effect of share-alike on a trained model is not stated. | Not a duplex candidate. Not accepted. |
| Common Voice Scripted Speech 27.0 Hindi | LICENSE UNCLEAR | VERIFIED Hindi | NOT AVAILABLE. The page says read speech. | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | CC0-1.0, plus a platform ban on re-hosting and on identifying speakers. Those extra terms are not reconciled here. | Pronunciation only, after a legal reading. Not accepted. |
| Common Voice Scripted Speech 27.0 English | LICENSE UNCLEAR | VERIFIED English | NOT AVAILABLE. The page says read speech. | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | Same CC0-1.0 plus the same two prohibitions. | Pronunciation only, after a legal reading. Not accepted. |
| LibriSpeech, OpenSLR 12 | ACCEPTABLE FOR COMMERCIAL MODEL TRAINING | VERIFIED English | NOT AVAILABLE. Read audiobooks. | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | OpenSLR states CC BY 4.0. | Pronunciation only. Not accepted. |
| FLEURS, `google/fleurs` | LICENSE UNCLEAR | PARTIALLY VERIFIED. Hindi and English are in the language lists. | NOT AVAILABLE. The card says the focus is read speech. | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | The card says CC-BY and does not give the version. | Pronunciation only after the version is identified. Not accepted. |
| IEMOCAP | NON-COMMERCIAL ONLY | UNKNOWN on the release pages opened | PARTIALLY VERIFIED. Acted dyads, scripted and improvised. | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN | The release form limits use to internal research and forbids commercial use of the data or derivatives. Academic email only. | Emotion reference only inside that research limit. Not accepted. |

## Attribution if a later acceptance occurs

These are the publisher requirements. They are not satisfied by this document.

- LDC: appropriate reference in scholarly publications. Citation strings are on the catalog pages.
- AMI and NOTSOFAR and IndicVoices and Vaani and LibriSpeech and FLEURS: CC BY attribution, with a link to the license and a change notice if the material is changed.
- Common Voice: do not identify speakers and do not re-host the files. CC0 is the named copyright dedication.
- GramVaani: no commercial attribution path exists until permission is granted.
- IEMOCAP: cite the 2008 paper and do not redistribute.
- MUCS: CC BY-SA 4.0 attribution and share-alike. Not adopted.

## Rights this matrix does not grant

A CC license does not, by itself, waive privacy, publicity, or moral rights. LDC non-member access is not commercial access. A challenge dataset’s audio is not cleared because a paper or a mirror describes it. No letter was sent.
