# MD-031 due diligence report

Research date: 2026-12-10.

Base commit: `42b3bbab3499e3b5c0583a50fa8936f9adb51e6f`.

Milestone verdict: `DUE_DILIGENCE_COMPLETED`.

No dataset was accepted. No audio was downloaded. No token was used. No message was sent to a publisher. The training gate was not edited.

## Sources opened

| URL | Type | What it supports |
| --- | --- | --- |
| https://github.com/microsoft/NOTSOFAR1-Challenge/ | Official repository README | CC BY 4.0 sentence. 237 meetings, about 6 minutes, 30 rooms, 4–8 attendees, 35 speakers. Close-talk training releases. Dev-set-2 removed from the open set. Simulated set described as almost 1000 hours. |
| https://www.chimechallenge.org/challenges/chime8/task2/data | Official challenge data page | Role-play statement. Device and close-talk layout. `gt_transcription.json` fields, including `word_timing`. Hashtags `#DebateOverlaps`, `#YesOkHmm`, `#TurnsNoOverlap`, `#NaturalMeeting`. Overlapping sample transcript. Alias identity. The challenge-only license sentence still on the page. |
| https://arxiv.org/html/2401.08887 | Publisher paper | About 315 meetings. Device-hour totals that are not distinct conversation hours. Role-play majority. Close-talk used for annotation. Overlap and interruptions named as phenomena, not as a label schema. |
| https://huggingface.co/datasets/ai4bharat/IndicVoices | Official dataset card, read in MD-030 and not re-fetched with a token | CC BY 4.0. Card-scale totals. Those totals are not Hindi conversational hours. |
| https://arxiv.org/html/2403.01926 | Official paper | 7,348-hour snapshot. Hindi train table of 65 hours and 287 speakers, not split by style. 44.1 kHz app recordings. 8 kHz telephone bridge. CC BY 4.0 and commercial-usage sentence. |
| https://arxiv.org/html/2403.01926v1 | Same paper’s appendix text | Participant instructions: commercial and non-commercial speech technology, privacy of registration details, and a request to sign a form. |
| https://groups.inf.ed.ac.uk/ami/corpus/ | Official corpus home | 100 hours. About two-thirds role-play. The rest natural. |
| https://groups.inf.ed.ac.uk/ami/corpus/overview.shtml | Official overview | Per-speaker transcripts, word times, dialogue acts, limited emotion annotation, CC BY purpose statement. |
| https://groups.inf.ed.ac.uk/ami/corpus/license.shtml | Official license | CC BY 4.0 text. |
| https://groups.inf.ed.ac.uk/ami/corpus/signals.shtml | Official signal notes | 48 kHz downsampled to 16 kHz WAV. Per-channel files. Participant ids such as `FEE005`. |
| https://groups.inf.ed.ac.uk/ami/corpus/annotation.shtml | Official annotation index | Dialogue-act groups, including backchannels and floor holding. |
| https://groups.inf.ed.ac.uk/ami/corpus/Guidelines/dialogue_acts_manual_1.0.pdf | Official annotation manual | `BACKCHANNEL` definition. Warning that “yeah” and “okay” are not always backchannels. |
| https://groups.inf.ed.ac.uk/ami/corpus/Guidelines/speech-transcription-manual.v1.2.pdf | Official transcription manual | Individual and mixed headset files. Transcripts intended to carry overlaps, interrupted words, and backchannels. |
| https://catalog.ldc.upenn.edu/LDC97S62 | Official catalog | About 260 hours, about 2,400 calls, 543 speakers, 8 kHz, 2-channel ulaw, English. Dialog-act documentation counts. Non-member license named. |
| https://catalog.ldc.upenn.edu/license/ldc-non-members-agreement.pdf | Official agreement | Noncommercial research and technology development. Commercial product requires for-profit membership before release. No redistribution outside the research group. |
| https://www.ldc.upenn.edu/data-management/using/licensing | Official licensing guide | Non-members cannot use LDC data in a commercial product or for commercial technology development. |
| https://web.stanford.edu/~jurafsky/manual.august1.html | Official SWBD-DAMSL coders manual | Tags `b` and `bh` are backchannels. Utterance tags, not frame overlap labels. |

## Conflicts

- NOTSOFAR: GitHub CC BY 4.0 versus the CHiME page’s challenge-only paragraph. Both were live on 2026-12-10. Meeting counts also differ: GitHub open release 237, paper about 315. Device-hours in the paper are not conversation hours.
- IndicVoices: the card’s 23.7K-hour description and the paper’s 7,348-hour table are different snapshots. Neither publishes current Hindi conversational hours.
- AMI: CC BY 4.0 grants copyright uses. The CC deed, incorporated by the license link, does not grant privacy or publicity rights.
- Switchboard: the dialog-act manual is public. The audio agreement is not. The manual does not license the recordings.

## Evidence that was not available

- NOTSOFAR sample rate.
- NOTSOFAR participant consent, withdrawal, and biometric terms.
- A single rights-holder statement that retires the CHiME challenge-only sentence.
- The signed IndicVoices consent form, withdrawal terms, and the released Hindi conversation channel count.
- AMI participant consent and a unique-speaker total.
- A machine-readable AMI overlap-event definition beyond the transcription guideline.
- Switchboard word alignments inside LDC97S62, as opposed to the ISIP pointer.
- LDC catalog price. It was not on the retrieved catalog text, so it is not stated.
- Any Hinglish label in these four releases.

## Legal blockers

- No named reviewer has approved any dataset.
- NOTSOFAR’s two license texts cannot both be followed.
- IndicVoices’ printed consent summary is not the signed form, and it does not define withdrawal of a trained model.
- AMI’s copyright license leaves privacy and publicity unresolved.
- Switchboard non-member terms exclude a commercial product. This project has no for-profit membership.
- None of the licenses states that trained weights are covered. That gap is not filled by assumption.

## Technical blockers

- NOTSOFAR has no interruption class and no backchannel class. Overlap is a hashtag plus timestamp geometry.
- IndicVoices does not document separate synchronized channels for the telephone bridge, and it does not publish the Hindi conversational hour split.
- AMI dialogue acts must not be copied onto `silence`, `backchannel`, `hold`, and `take_floor` without a reviewed crosswalk. Most of the corpus is role-play.
- Switchboard backchannels are utterance tags. Overlap and interruption are not labels. The 8 kHz telephone audio is not 24 kHz.

## Language gaps

Hindi is only partially supported, by IndicVoices, without a current conversational hour count. English is documented for NOTSOFAR-1, AMI, and Switchboard, with the license and label limits above. IndicVoices is not an English corpus. Hinglish is `NOT AVAILABLE` for all four.

## Phase fit if a human later clears the blockers

| Candidate | Phase | Not this phase |
| --- | --- | --- |
| NOTSOFAR-1 | English Phase 2, and Phase 4 only after a timestamp-overlap rule is written | Hindi, Hinglish, pronunciation-only |
| IndicVoices | Hindi Phase 1 or Phase 2 after channel and hour evidence | Duplex labels, Hinglish |
| AMI | English Phase 2 and Phase 3 after the crosswalk | Automatic turn-id conversion, Hinglish |
| Switchboard | English Phase 2 and Phase 3 after membership and an overlap decision | Phase 4 as shipped, Hinglish, commercial use |

## Recommendations

- NOTSOFAR-1: `CANDIDATE_REMAINS_BLOCKED`. Strongest structure for English overlap. Do not accept it while the CHiME page still forbids commercial use.
- IndicVoices: `CANDIDATE_REMAINS_BLOCKED`. Do not treat collection-wide hours as Hindi conversation.
- AMI: `CANDIDATE_REMAINS_BLOCKED`. Do not map dialogue acts automatically. Do not treat CC BY 4.0 as a privacy waiver.
- Switchboard-1 Release 2: `CANDIDATE_REMAINS_BLOCKED`. Do not use it for a commercial model on the non-member agreement. Do not invent overlap labels from the two channels.

## Next human actions

1. A named legal reviewer decides whether the NOTSOFAR GitHub sentence or the CHiME sentence controls, and whether trained weights are in scope.
2. The same reviewer reads the IndicVoices signed consent, including withdrawal, before any Hindi file is requested.
3. The same reviewer decides whether AMI personality and privacy rights block commercial use.
4. The project owner decides whether to seek LDC for-profit membership. This milestone does not seek it.
5. Only after Gate E, and in a separate decision, may anyone authorize a download. Training stays a further decision.

## Invariants checked

Command: the existing `.venv-windows-cpu` interpreter imported `training_gate.evaluate` and `project_gate.project_status`, and hashed local frozen files. It did not train and did not download.

- Gate decision: `DENY`. `training_authorized` false.
- `training_allowed` false. `recruitment_allowed` false. `external_dataset_downloads_enabled` false.
- Consent `approved` false. `legal_review_completed` false.
- EnCodec SHA-256 `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`, 93,171,529 bytes.
- d1 blob `e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa`.
- EnCodec adapter blob `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953`.
- Canonical dataset SHA-256 `f0ffe0e4ffd478fc0aa1b709e2e19f858430141fe0d508c3f4b516275977f216`, 288,546 bytes.
- Manifest SHA-256 `edf35b3e7f4909e520bb2816a5ac21454d220c65dc799fc31e0582f1172e8fdb`.
