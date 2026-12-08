# Recording instructions

Record only after the consent text for version `md003a2-draft-1` has been reviewed and the participant has agreed. These prompts are collection aids. Reading them into a microphone does not create consent.

## Format

- Container: WAV
- Encoding: 16-bit linear PCM
- Sample rate: 24,000 Hz
- Channels: one speaker per file, mono. Use stereo only when two consented speakers are actually on the two channels, and store `speaker_a_hash` and `speaker_b_hash`.
- Peak level below clipping. Leave a quiet moment and normal speech in the same take so a later noise check has something to measure.
- One file is between 1 second and 30 minutes. Prefer many short takes over one long file.
- Language label: `hindi`, `english`, or `hinglish`.
- Script label: `devanagari` or `latin_hindi` for Hindi, `english` for English, `hinglish` for Hinglish. The transcript must use that script.
- Do not ask for a name, address, phone number, employer, health details, beliefs, finances, government ids, or private facts about another person.

## How to run a session

Assign a pseudonym that is not the person's name. Hash it with SHA-256 and put only the hex digest in `speaker_hash`. Set `speaker_hash_method` to `sha256-pseudonym`. Keep the pseudonym map outside the repository.

Each speaker belongs to one of `train`, `validation`, or `test`. Do not put the same speaker in two splits.

Use several prompts in the session. Change pace. Leave real pauses. A session that repeats one written sentence is not acceptable for this pilot.

## Prompts

Use the same situations in whichever language and script the session is collecting.

1. Describe the room. Do not name anyone who is there.
2. Ask a short question about the weather, pause, then answer it in one sentence.
3. Count from one to twenty at a comfortable pace. Pause. Count backward faster.
4. Give directions from a door to a window. Include at least one pause.
5. Tell a made-up story of a few sentences about a bus and a cup of tea. Stop once in the middle.
6. Recommend a food, without saying where you live or who you were with.
7. Say one neutral sentence slowly, then the same sentence at a normal pace, then faster. Do not spend the session on this single sentence.
8. Wait about two seconds, then answer as if someone asked whether the window is open.
9. With two consented speakers: one asks a simple question, the other answers, and one adds a short "hmm", "haan", or "yeah" while the other is still finishing.
10. Explain how to make tea, with a breath between the steps.

## After the take

Write the transcript you actually heard. Record `consent_timestamp` in UTC (`2026-12-02T12:00:00Z`). Add the row to `datasets/manifests/`, not to `datasets/collection/manifest_template.json`. Run both validators. Recruitment stays closed while `datasets/collection/consent_review.json` is unapproved. If a check fails, the take is rejected until it is re-recorded or the metadata is corrected. Do not invent a passing result.
