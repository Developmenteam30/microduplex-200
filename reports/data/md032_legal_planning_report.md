# MD-032 legal planning report

Planning date: 2026-12-10.

Starting commit: `337fbf6f39890345b51a9070a2b69499bd381894`.

Verdict: `LEGAL_REVIEW_PLANNING_COMPLETED — REAL_DATA_GATE_DENY`

This report plans human decisions. It is not legal approval and it is not dataset acceptance.

## Four decisions

| Candidate | Inherited decision | Human decision still open | Owner role | Reviewer role | Status |
| --- | --- | --- | --- | --- | --- |
| NOTSOFAR-1 | `CANDIDATE_REMAINS_BLOCKED` | Which publisher sentence controls, and whether commercial training, weights, derivatives, and distribution are covered. | Project owner, person `UNASSIGNED` | Qualified legal reviewer, person `UNASSIGNED` | `PENDING` |
| IndicVoices | `CANDIDATE_REMAINS_BLOCKED` | Whether the signed consent covers commercial training, withdrawal, retention, deletion, and already-trained weights, and whether Hindi conversation files are separate synchronized channels with a known hour count. | Project owner, person `UNASSIGNED` | Qualified legal reviewer, person `UNASSIGNED`. Channel and hours: Technical/data reviewer, person `UNASSIGNED` | `PENDING` |
| AMI Meeting Corpus | `CANDIDATE_REMAINS_BLOCKED` | Whether privacy, publicity, personality, biometric rights, and participant permission are enough for commercial training and distribution beyond CC BY 4.0. | Project owner, person `UNASSIGNED` | Qualified legal reviewer, person `UNASSIGNED` | `PENDING` |
| Switchboard-1 Release 2 | `CANDIDATE_REMAINS_BLOCKED` | Whether to pursue LDC for-profit membership, and whether to fund overlap and interruption annotation. No price is assumed. | Project owner, person `UNASSIGNED` | Qualified legal reviewer, person `UNASSIGNED`, only after an agreement exists | `PENDING` |

## Known

- MD-031 did not accept any of the four.
- NOTSOFAR’s GitHub text and the CHiME challenge-only sentence were both still in conflict on 2026-12-10. This plan does not prefer either sentence.
- IndicVoices’ paper prints participant instructions. Those instructions are not the signed form.
- AMI’s license page is CC BY 4.0. The CC deed leaves privacy, publicity, and moral rights in place.
- Switchboard’s non-member agreement excludes a commercial product. Membership price was not on the catalog text used in MD-031.
- Hinglish is not documented for any of the four.
- The live training gate returns `DENY`.

## Unknown, and left pending

- Who will serve as project owner, qualified legal reviewer, and technical/data reviewer.
- The rights holder’s controlling license for NOTSOFAR-1.
- Whether trained weights are covered for any candidate.
- The signed IndicVoices consent, withdrawal effect, Hindi conversational hours, and channel layout.
- Whether AMI participant permissions cover a commercial speech model.
- Whether this project will seek LDC membership or pay for new overlap and interruption labels.
- Any LDC price.

## Required human actions

1. Assign a real project owner, a qualified legal reviewer, and a technical/data reviewer. Until then each person field stays `UNASSIGNED`.
2. The project owner decides whether to seek the NOTSOFAR written statement. This repository does not send that request.
3. The legal reviewer reads the IndicVoices signed consent before anyone asks for restricted audio.
4. The legal reviewer writes an AMI opinion that treats CC BY 4.0 as copyright only.
5. The project owner decides, without contacting LDC in this milestone, whether membership and new annotation are worth pursuing.
6. Dataset acceptance, download, and training each need their own later written approval.

## Outstanding blockers

All four candidates remain `CANDIDATE_REMAINS_BLOCKED`. Legal review is not completed. No dataset is accepted. Download, recruitment, recording, and training are not authorized.

## Invariant checks

These commands were run on 2026-12-10 with `.venv-windows-cpu` Python. No package was installed.

Gate and hash command: import `training_gate.evaluate` and `project_gate.project_status`, hash the EnCodec file, the canonical dataset, the manifest, and the git blobs of `microduplex/dialogue_d1.py` and `microduplex/encodec_stream.py`.

Results:

- Gate decision `DENY`. `training_authorized` false.
- `training_allowed` false. `recruitment_allowed` false. `external_dataset_downloads_enabled` false. `dataset_acceptance_allowed` false.
- Consent `approved` false. `legal_review_completed` false. `reviewer` null.
- EnCodec SHA-256 `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`, 93,171,529 bytes.
- d1 git blob `e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa`.
- Streaming adapter git blob `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953`.
- Canonical dataset SHA-256 `f0ffe0e4ffd478fc0aa1b709e2e19f858430141fe0d508c3f4b516275977f216`, 288,546 bytes.
- Manifest SHA-256 `edf35b3e7f4909e520bb2816a5ac21454d220c65dc799fc31e0582f1172e8fdb`.

The working-tree bytes of those two Python files hash differently from the git blobs (`5cdbfc59…` and `1de9a858…`). MD-032 did not edit them. The frozen value used here is the git blob.

Unit tests:

`python -m unittest tests.unit.test_md017_design tests.unit.test_md018_reactivation tests.unit.test_md019_reactivation`

4 tests, 3 passed, 1 failed. `test_md017_design` and `test_md018_reactivation` passed, including `DENY` and unapproved consent. `test_development_commands_are_not_rejected_for_the_hold` passed: `scripts/train_codec.py --steps 1` exited 2 with “not authorized”, and `reports/md019_not_a_run.json` was not created. `test_project_is_active_and_restricted_work_stays_closed` failed at the working-tree hash of `dialogue_d1.py` before it reached the EnCodec assert. The git blob still matches. The file was not rewritten to satisfy the test.

## Recommendation

Keep the real-data gate at `DENY`. The next work is assignment of the three roles and the written evidence each register row names. That work is outside this milestone. Do not download, contact a publisher, recruit, record, or train on the strength of this plan.
