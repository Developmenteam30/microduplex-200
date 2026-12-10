# MD-031 acceptance matrix

Research date: 2026-12-10. No dataset is accepted. Allowed cell values are `VERIFIED`, `PARTIALLY VERIFIED`, `UNKNOWN`, and `NOT AVAILABLE`.

Citations for each cell are in `docs/data/md031_candidate_due_diligence.md` and `reports/data/md031_due_diligence_report.md`.

## Comparison

| Dimension | NOTSOFAR-1 | IndicVoices | AMI | Switchboard-1 Release 2 |
| --- | --- | --- | --- | --- |
| Commercial training rights | PARTIALLY VERIFIED | PARTIALLY VERIFIED | PARTIALLY VERIFIED | NOT AVAILABLE |
| Derivative model rights | UNKNOWN | UNKNOWN | UNKNOWN | NOT AVAILABLE |
| Participant consent | UNKNOWN | PARTIALLY VERIFIED | UNKNOWN | UNKNOWN |
| Privacy and personality rights | UNKNOWN | PARTIALLY VERIFIED | UNKNOWN | UNKNOWN |
| Attribution obligations | PARTIALLY VERIFIED | VERIFIED | VERIFIED | VERIFIED |
| Redistribution rights | PARTIALLY VERIFIED | VERIFIED | VERIFIED | NOT AVAILABLE |
| Hindi coverage | NOT AVAILABLE | PARTIALLY VERIFIED | NOT AVAILABLE | NOT AVAILABLE |
| English coverage | VERIFIED | NOT AVAILABLE | VERIFIED | VERIFIED |
| Hinglish coverage | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE | NOT AVAILABLE |
| Natural conversation | PARTIALLY VERIFIED | PARTIALLY VERIFIED | PARTIALLY VERIFIED | VERIFIED |
| Two-sided audio | VERIFIED | UNKNOWN | VERIFIED | VERIFIED |
| Speaker identity | VERIFIED | UNKNOWN | VERIFIED | VERIFIED |
| Timestamps | VERIFIED | UNKNOWN | VERIFIED | UNKNOWN |
| Transcripts | VERIFIED | PARTIALLY VERIFIED | VERIFIED | VERIFIED |
| Turn-taking labels | PARTIALLY VERIFIED | NOT AVAILABLE | PARTIALLY VERIFIED | PARTIALLY VERIFIED |
| Overlap labels | PARTIALLY VERIFIED | NOT AVAILABLE | PARTIALLY VERIFIED | NOT AVAILABLE |
| Interruption labels | NOT AVAILABLE | NOT AVAILABLE | PARTIALLY VERIFIED | NOT AVAILABLE |
| Backchannel labels | NOT AVAILABLE | NOT AVAILABLE | PARTIALLY VERIFIED | PARTIALLY VERIFIED |
| Mobile model training relevance | PARTIALLY VERIFIED | PARTIALLY VERIFIED | PARTIALLY VERIFIED | PARTIALLY VERIFIED |

Commercial training rights for Switchboard are `NOT AVAILABLE` to a non-member. A for-profit membership is a different contract, and this project does not have it. AMI’s copyright grant is CC BY 4.0. The matrix cell stays `PARTIALLY VERIFIED` because that grant does not include privacy or publicity, so it is not clearance to train a commercial speech model. AMI and Switchboard backchannel cells stay `PARTIALLY VERIFIED` because the published classes are dialogue acts or utterance tags, not this project’s frame labels. IndicVoices English is `NOT AVAILABLE`: the release is not an English corpus, and English words inside Hindi are not treated as English coverage.

Mobile relevance is `PARTIALLY VERIFIED` for all four because each is speech that could later be encoded at 24 kHz, 8 codebooks, and 75 Hz, and none is a mid-range mobile training measurement. NOTSOFAR and AMI and Switchboard would need a documented resample. IndicVoices conversation audio in the paper is 8 kHz. No row was trained.

## Acceptance gates

A dataset needs every applicable gate. None of the four passes.

### Gate A — Commercial rights

| Test | NOTSOFAR-1 | IndicVoices | AMI | Switchboard |
| --- | --- | --- | --- | --- |
| Exact license identified | Fail. GitHub says CC BY 4.0. The CHiME page still says challenge-only. | Partial. Card and paper say CC BY 4.0. | Pass. CC BY 4.0. | Pass. LDC non-member agreement. |
| Commercial training permitted or signed | Fail. The two publisher pages conflict. | Partial. Card, paper, and printed instructions say commercial speech technology. The signed form was not opened. | Partial. Copyright use is inside CC BY 4.0. Privacy and publicity are outside that grant. | Fail for a commercial product. |
| Derivative weights reviewed | Fail. Not stated. | Fail. Not stated. | Fail. Not stated. | Fail. Commercial product use needs membership first. |
| Attribution and redistribution written down | Partial. | Pass for CC BY 4.0 attribution. | Pass. | Pass. Redistribution of the data is restricted. |

### Gate B — Consent and privacy

| Test | NOTSOFAR-1 | IndicVoices | AMI | Switchboard |
| --- | --- | --- | --- | --- |
| Recording consent document | Fail. Not found. | Partial. Instructions are in the paper. The signed form was not found. | Fail. Not found. | Fail. Not found. |
| Scope covers this use | Fail. | Partial. The printed sentence names commercial and non-commercial speech technology. It does not name this model. | Fail. | Fail. |
| Privacy, publicity, personality, biometric review | Fail. | Partial. Registration details are said not to be shared. Biometric and personality rights are not stated. | Fail. The CC deed leaves those rights in place. | Fail. |
| Withdrawal and retention | Fail. | Fail. Not in the printed instructions. | Fail. | Fail. |
| Named legal reviewer for this project | Fail. | Fail. | Fail. | Fail. |

### Gate C — Technical suitability

| Test | NOTSOFAR-1 | IndicVoices | AMI | Switchboard |
| --- | --- | --- | --- | --- |
| Audio structure understood | Partial. Close-talk and far-field are documented. Sample rate is not. | Partial. 44.1 kHz single-speaker and 8 kHz bridge are in the paper. Channel count of the bridge is not. | Pass. 16 kHz WAV, many channels, per-speaker headsets. | Pass. 8 kHz, two channels. |
| Speaker and channel map | Pass for close-talk aliases. | Fail. Released field layout was not opened. | Pass for the published id and channel examples. | Pass. Two channels, two subjects. |
| Time alignment | Pass for transcript and word times. | Fail. | Pass for word times and a shared timeline. | Fail. ISIP alignments are named, not shown to be in this release. |
| Transcripts and labels, or an authorized annotation plan | Partial. Transcripts and word times exist. Interruption and backchannel classes do not. | Fail for duplex labels. | Partial. Dialogue acts exist. The turn crosswalk does not. | Partial. Dialog-act tags exist. Overlap and interruption labels do not. |
| Natural versus read or acted | Partial. Role-play is the stated design. | Partial. Read, extempore, and role-play calls are mixed. | Partial. About two-thirds role-play. | Pass. Telephone conversations. |
| Missing duplex labels not invented | Pass. This review does not invent them. | Pass. | Pass. | Pass. |

### Gate D — Product suitability

Hindi conversational hours are not established for any candidate. Hinglish is not established for any candidate. Full-duplex relevance is partial for NOTSOFAR and AMI and is weaker for Switchboard because overlap is unlabelled. IndicVoices is Hindi speech coverage until the bridge channels and the duplex labels are shown. Each limitation is recorded in the due-diligence note. Phase assignment there is conditional. It is not an acceptance.

### Gate E — Project authorization

Dataset acceptance is not approved. Consent review remains unapproved. Download authorization is false. Training authorization remains `DENY` and is a separate decision. Gate E fails for every candidate.

## Decision

| Candidate | Decision | First human decision required |
| --- | --- | --- |
| NOTSOFAR-1 | `CANDIDATE_REMAINS_BLOCKED` | The rights holder must say which license text controls, in a form a named reviewer can accept. |
| IndicVoices | `CANDIDATE_REMAINS_BLOCKED` | A reviewer must read the signed consent and the released Hindi conversation files’ channel layout. |
| AMI | `CANDIDATE_REMAINS_BLOCKED` | A reviewer must accept or reject the privacy and publicity gap left by CC BY 4.0. |
| Switchboard-1 Release 2 | `CANDIDATE_REMAINS_BLOCKED` | A decision to seek, or not seek, LDC for-profit membership, plus a decision on overlap annotation. |
