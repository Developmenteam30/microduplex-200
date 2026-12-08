# MD-017 data requirements

These hour counts are planning assumptions. They are not established requirements. Nothing was downloaded and nobody was contacted. Verified conversational hours on disk remain 0. FLEURS remains 14.900 hours of Hindi and English read speech and does not fill any cell below.

Each recording is two channels on one clock, with pseudonymous speaker ids, Hindi or English or Hinglish, and explicit marks for speech, silence, activity, turn, overlap, interruption, and backchannel. A missing mark stays missing.

| Scale | Hours per language | Sessions | Speaker pairs | Why this number |
| --- | ---: | ---: | ---: | --- |
| Minimum research experiment | 2 | 8 | 8 | 2 hours is 540,000 frames at 75 Hz. That can draw a loss curve and a speaker-disjoint split. It cannot show diversity |
| Initial usable prototype | 20 | 40 | 40 | Ten times the probe, so more than one pair and more than one room per language. Not a commercial claim |
| Commercial-quality floor | 100 | 100 | 100 | A reviewer can replace this. No listening study set it |

Annotation effort, also unverified: 6 annotator-hours per recorded hour for two speakers plus the duplex events. On the minimum set that is 6 languages-hours times 6, or 36 annotator-hours. Treat that factor as a guess to be replaced after the first real hour is marked.

Natural pauses are silence spans, not unlabeled gaps. Companion and user activity are separate tracks. Simultaneous speech is an overlap span, not a mixdown.
