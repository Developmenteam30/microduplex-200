# MD-016 dataset interface

`load_for_training` reads the authorization report and returns `DENY` with an empty accepted list. It does not open participant audio and it does not download a corpus.

A synthetic row is accepted only inside `validate_row(..., synthetic_only=True)` when every one of these is true:

- Provenance is `md016-synthetic-fixture`.
- Consent reference is `md016-synthetic-only`. That string is not a human approval.
- Commercial-use reference is `not_applicable_synthetic`.
- Language is Hindi, English, or Hinglish.
- Sample rate is 24,000.
- Channel ids are `[0, 1]`.
- Codec target space is `encodec`. The value `mimi` is rejected.
- The row says `real_participant` is false and `real_conversation` is false.

Missing provenance, a foreign corpus name, or a "granted" commercial-use string fails the synthetic check. Overlap, interruption, and backchannel status on the fixture default to `unlabeled`. The collator stores a missing label as `None`, not as class 0.
