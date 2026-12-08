# MD-014 recording specification

This specification applies only after a reviewed consent decision and an explicit lift of the project hold. It does not authorize a recording session.

Each conversation is two audio files that share one clock: the user file and the companion file. The original capture is kept. A 24 kHz, 16-bit PCM copy may be made for the frozen EnCodec encoder. That copy does not replace the original. Names in the training manifest are pseudonymous speaker ids. A legal name, phone number, or address stays off the manifest and out of git.

A row carries `conversation_id`, `recording_id`, `speaker_id`, `channel_id`, `sample_rate`, `bit_depth`, `duration`, `language`, `device`, `recording_environment`, `provenance_reference`, `consent_reference`, `recording_timestamp`, and `split`, plus the two audio paths. `sample_rate` for the processed copy is 24,000. `language` is `hindi`, `english`, or `hinglish`. `split` is `train`, `validation`, or `test`.

The two speaker ids on one conversation are different people. The same person does not appear in train and in validation or test. A row whose provenance says the sides were unrelated recordings mixed together is rejected. One mono file is not recorded as two channels.

The checker in `microduplex/md014_quality.py` reads files and does not write them. It cannot validate a consent reference while `consent_review.json` says the draft is unapproved.
