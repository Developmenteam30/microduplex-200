# MD-015 governance decision package

Package version `md015-review-1`. This package is for a human decision and a qualified legal reading. It does not grant approval, does not lift `PROJECT_HOLD`, and does not choose an option.

Stored facts, unchanged by this package:

| Item | State |
| --- | --- |
| Architecture | Candidate C, 3,982,720 parameters |
| Neural package | 109,102,409 bytes |
| Configuration hash | `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220` |
| Project status | `PROJECT_HOLD` |
| Training | `TRAINING_BLOCKED` |
| Recruitment | Disabled |
| Downloads | Not authorized |
| Stored consent | `md003a2-draft-1`, scope `md003_codec_research`, not approved |
| Local FLEURS | 53,640.953 usable seconds (14.900 hours), Hindi and English read speech |
| Hinglish conversational rows | 0 |
| Two-channel conversational rows | 0 |
| Overlap, interruption, backchannel labels | 0 |

The proposed text in `docs/MD015_REVISED_CONSENT_DRAFT.md` is version `md015-consent-draft-0`. It is not the stored consent. It has no signature.

## Option A — maintain PROJECT_HOLD

What stays blocked: recruitment, recording, dataset acceptance, dataset download, and Candidate C training. The codec-only draft stays unapproved. Public corpora stay outside the training set.

Risks this option avoids: recording people under a form that does not describe companion training, treating a CC or LDC page as product permission, and building a checkpoint from audio the project cannot withdraw cleanly.

Evidence still required before any later reconsideration: a named data controller, a retention period, a legal basis, a jurisdiction, reviewer sign-off with an evidence reference and a timestamp, and a decision on withdrawal after a checkpoint exists. Those fields are blank in this package.

Reconsideration can be opened only by a new organizational decision that replaces this hold. A completed draft, a passing test, or this package does not do that.

## Option B — submit the revised consent for formal review

Submission means a person sends `md015-consent-draft-0` to the organization's reviewer. Submission is not approval. Recruitment stays off after submission.

Before recruitment could begin, all of the following would still be required, each with its own evidence: the reviewer accepts the text, the data controller is named, retention and jurisdiction are filled in, the privacy and security review accepts storage and processors, any required ethics review accepts the recording plan, `PROJECT_HOLD` is lifted by a separate recorded decision, and a further written authorization names either a licensed corpus or a recording round. Gate G1 does not open G3 or G4.

## Consequences

Option A leaves the model untrained on conversational audio and leaves Hindi, English, and Hinglish duplex behavior unmeasured. Option B spends review time and, if the text is later approved, creates a duty to honor withdrawal, deletion, and the checkpoint rule the organization chooses. Neither option is selected here. The decision owner is the organizational project owner together with the qualified legal reviewer. Names are not filled in.
