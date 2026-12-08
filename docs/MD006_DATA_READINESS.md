# MD-006 data readiness

No corpus was downloaded. No participant was contacted. The recruitment hold in `docs/MD003A5_PROJECT_HOLD.md` is unchanged: status `PROJECT_HOLD`, recruitment not allowed, recordings 0, usable minutes 0.

| Blocker | Record |
| --- | --- |
| Consented two-channel conversation | Not present. MD-003A3 records 0 Hindi, 0 English, and 0 Hinglish minutes. Consent text is still draft `md003a2-draft-1`. |
| Hinglish conversational audio | No accepted Hinglish set. MD-003A6 found no Hinglish candidate that cleared review. FLEURS has no Hinglish split. |
| Overlap annotations | None on an accepted manifest. MD-002 defines the label. MD-005 does not treat mixed FLEURS clips as overlap supervision. |
| Interruption annotations | None. |
| Backchannel annotations | None. |
| Commercial training rights | Not established. FLEURS is read speech under its own terms and does not create duplex labels. The EnCodec checkpoint's commercial status remains the MD-004E finding. |
| Teacher model and teacher data | No teacher is approved. MD-002 left the teacher licence open. MD-005 does not fetch one. |

FLEURS can support a later single-stream codec-token warmup only, and only after a training approval that this milestone does not grant. It cannot teach full duplex.

The frame-step benchmark used dummy token ids. It does not reduce this list.
