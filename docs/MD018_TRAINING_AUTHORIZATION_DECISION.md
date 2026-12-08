# MD-018 training authorization

Training is not authorized. The gate in `microduplex/training_gate.py` still returns `DENY`. Candidate C optimizer steps in this milestone: 0. Historical MD-013 through MD-017 reports were not edited.

The owner's instruction does not pass a gate. No gate is marked not applicable. MD-017 did not approve a design that drops the teacher.

| Gate | Result | Evidence | Missing | Who decides |
| --- | --- | --- | --- | --- |
| G1 Revised consent approved | Not passed | `consent_review.json`: `approved` false. `md015-consent-draft-0` is a draft | The approval document, its date, its body, and its hash | The legal reviewer named on that document. None is named here |
| G2 Data rights verified | Not passed | FLEURS card is CC-BY-4.0 and is not accepted. Other corpora are not local and were not upgraded | A recorded acceptance for the specific task | The person who can accept a licence for this project. Not named |
| G3 Hold lifted | Not passed | `project_status()` is `PROJECT_HOLD`. The reactivation note does not change that file | Controller, contacts, retention, submission, reviewer, evidence, matching hash | The authority in the hold rules. Not named |
| G4 Collection or download authorized | Not passed | Recruitment is off. Downloads are off | A separate written authorization | The same authority, after G3 |
| G5 Provenance verified | Not passed | Conversational rows: 0. FLEURS provenance is the local licence note only | An accepted dataset whose provenance matches the experiment | The technical data owner. Not named |
| G6 Annotations verified | Not passed | Overlap, interruption, and backchannel counts are 0 | Those marks, on audio the task requires | The technical data owner |
| G7 Teacher resolved | Not passed | No teacher checkpoint. Distillation weight is 0. That does not waive the gate | An approved design that either names a teacher or records why this experiment has none | The person who approves the training design |
| G8 Candidate C review passed | Not passed | MD-013 verdict remains `TRAINING_BLOCKED`. The shape check this round matched that shape | A readiness review that is allowed to pass | The technical reviewer, after G1–G7 |
| G9 Written training authorization | Not passed | No reference and no timestamp | A named authorization of one experiment | A named person, after G8 |

Next human decisions:

1. Provide the legal approval file, or its path.
2. Name the data controller, both contacts, and the retention terms if the hold is to be lifted.
3. Decide whether the local FLEURS audio may be used for a limited token experiment.
4. Write a G9 authorization only after the earlier gates have evidence. Name the experiment. Do not treat A or B as C.
