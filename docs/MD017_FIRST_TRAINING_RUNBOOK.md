# MD-017 first training runbook

This runbook stops at the authorization gate. It does not start Candidate C training.

## Identity

Experiment ids look like `MD017-C-<stage>-<seed>-<data-hash>`. A synthetic dry run inserts `SYNTHETIC` after `MD017`, for example `MD017-SYNTHETIC-C-A-20261207`. A file without `SYNTHETIC` is not a synthetic test. A file with `SYNTHETIC` cannot be labeled trained.

The configuration id is the recomputed hash `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220`. A run whose hash differs does not start.

## Before any future authorized run

1. Read `evaluate` in `microduplex/training_gate.py`. All nine gates must be passed on stored evidence. Today they are not. `request_training` raises.
2. Record dataset provenance, licence reference, and consent reference. A missing provenance is a reject.
3. Record the seed, the software versions, and the hyperparameter table, including which cells are still unvalidated.
4. Encode companion audio with the frozen EnCodec checkpoint. Do not substitute Mimi ids.
5. Write logs, a validation report, and the checkpoint hash. Compare to the previous hash before replacing anything. Rollback is the previous hash, kept outside the production name until the run is real.
6. Synthetic checkpoints stay out of production directories and keep `trained: false`.

## What this milestone already did

It recomputed the hash, copied the MD-013 timing into an extrapolation, and wrote the stage plan. It did not call an optimizer on Candidate C, did not download data, and did not lift the hold.

## Stop conditions

Stop if the gate is `DENY`, if the yaml hash changes, if a label is missing and the loader would treat it as a negative, or if a checkpoint would be marked trained without a G9 record. Machine unlearning is not a stop-condition remedy. The MD-015 withdrawal choice is still open.
