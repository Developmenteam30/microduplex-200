# MD-014 annotation specification

No annotation file was created from a guess. Local annotated conversations: 0.

Event types the future guide has to use, each with a start and an end on the shared clock:

`SPEECH`, `SILENCE`, `BACKCHANNEL`, `INTERRUPTION`, `OVERLAP`, `LAUGHTER`, `NON_SPEECH_VOCALIZATION`.

Each segment records speaker pseudonym, start, end, event type, transcript, language, confidence, and, when one exists, the other segment it overlaps or interrupts. Times are seconds on the shared clock. End is greater than or equal to start.

Rules for the annotator, once a guide is approved:

- Simultaneous speech is `OVERLAP` on the shared interval, and each speaker keeps their own `SPEECH` span. Overlap is not deleted to force a single turn.
- A short response while the other person continues is `BACKCHANNEL`. It is not relabelled as a floor change.
- An interruption records the interrupted span and the incoming span. A cut-off word stays in the transcript as heard.
- A partial utterance is `SPEECH` with the words that were heard. It is not completed by the annotator.
- Silence is an explicit span, not an unlabeled gap that later becomes a negative label.
- Code-switching inside a turn can carry more than one language mark. Hinglish is a first-class language value, not a Hindi row with English words ignored.
- Unintelligible speech uses the language value `unintelligible` and an empty transcript. It is not given invented words.

Confidence is the annotator's mark. A missing mark stays missing. The loss masks from MD-013 still apply: a missing label is not stored as a negative class.
