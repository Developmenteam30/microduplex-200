# Collection materials

These files are blank instructions for a future consented pilot. They are not recordings, not signatures, and not consent approvals.

- `recording_consent_template.md` is a draft. Do not ask anyone to record until an appropriate reviewer has accepted the consent text and the handling procedure.
- `recording_instructions.md` is the session script for Hindi, English, and Hinglish.
- `manifest_template.json` has an empty `recordings` list. The validator ignores `required_fields`. Do not put an example WAV path here.

After a real session, store the WAV under `datasets/audio/` and add the row to a JSON or JSONL file in `datasets/manifests/`. Both audio and a filled consent form stay out of git. Then run:

```bash
PYTHONPATH=. python3 scripts/validate_speech_dataset.py --manifest datasets/manifests/pilot.json --report reports/md003a_dataset_validation.json
PYTHONPATH=. python3 scripts/validate_acquisition.py
```

A row must pass both commands. The acquisition command adds consent-workflow checks. It does not turn off the speech checks. `consent_review.json` records the unapproved draft. Do not mark it approved.
