# MD-016 checkpoint governance

Format `md016-synthetic-1` stores a disposable probe. The payload sets `trained` to false, `synthetic` to true, architecture id `md016-disposable`, provenance `md016-synthetic-fixture`, and the synthetic authorization string. A file whose `trained` flag is true is refused on load. A resume into a different architecture id is refused.

The writer rejects paths whose parts include `checkpoints`, `production`, or `models`, and it rejects file names `candidate_c`, `c_compact`, `dialogue_d1`, `d1`, and `encodec`. Frozen d1 and the Candidate C baseline writer in `candidate_c_checkpoint.py` were not changed. That writer still refuses a trained Candidate C file.

`quarantine` moves a synthetic file into a caller-supplied directory and records a hash. The result sets `unlearning_claimed` to false. MD-015 still has no chosen rule for a checkpoint that has already absorbed a person. This function is not that rule, and it is not machine unlearning.

No Candidate C trained checkpoint was created.
