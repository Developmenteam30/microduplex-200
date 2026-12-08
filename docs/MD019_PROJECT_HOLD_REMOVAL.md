# MD-019 project hold removal

The blanket hold is removed. `project_status()` returns `PROJECT_ACTIVE`, and `project_hold` is false.

What changed:

- The owner decision is stored in `reports/md019_project_status.json` and checked by `hold_removed()`.
- Engineering and synthetic testing follow that active status.
- `scripts/train_codec.py` still refuses `--data` because participant training is not authorized. The refusal no longer says the project is on hold. A smoke run does not need the hold to be in force.
- `scripts/train_fleurs_codec.py` and `scripts/evaluate_codec_candidate.py` refuse when recruitment or participant training is open. They no longer require the status string `PROJECT_HOLD`.
- `scripts/report_project_hold.py` no longer rewrites `reports/md003a5_project_status.json` once the live status has left the hold. That file remains the 2 December record.

What did not change:

- Consent `md003a2-draft-1` is unapproved. Legal approval is not verified.
- No data controller, contact, retention period, or legal basis was added.
- Gates G1, G2, and G4 through G9 are not passed.
- Gate G3 is passed because this decision removes the hold. Passing G3 does not authorize training. `evaluate()` still returns `DENY`.
- Environment variables are not read by the gate.
