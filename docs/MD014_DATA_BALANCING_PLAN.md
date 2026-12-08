# MD-014 data balancing plan

Three columns are kept apart. Only the first has numbers, and those numbers are read speech.

| | Verified on disk | Approved for conversational training | Proposed, not collected |
| --- | --- | --- | --- |
| Hindi | FLEURS usable read-speech seconds are inside the 53,640.953 total | 0 | Two-channel conversations still have to be licensed or recorded |
| English | Same FLEURS total, plus LibriSpeech not present | 0 | Same |
| Hinglish | 0 rows | 0 | Has to be collected or licensed. Nothing local can be rebalanced into it |
| Two-channel hours | 0 | 0 | Required for the duplex loss |
| Overlap, interruption, backchannel spans | 0 | 0 | Required as real marks, not as guessed negatives |
| Speakers | FLEURS has no speaker id | 0 consented speakers | Splits have to be speaker-disjoint |
| Environments | Not a conversational inventory | 0 | More than one room and device, so a single desk does not define the set |

An equal split across the three languages is not a target by itself. Hindi and English already have read-speech hours that do not teach overlap. Hinglish has none, so an equal-hour rule would hide a missing language behind two read-speech corpora. The product needs each language in the same model, including code-switching, so a future reviewer sets a minimum of consented two-channel conversations per language after the hold lifts. The 1,800-second-per-language figure in the codec pilot code is a read-speech pilot constant. It is not reused here as a duplex quota.

Conversation length, overlap rate, interruption rate, and backchannel rate stay unset until real annotations exist. Inventing those rates would become a fake target. Speaker counts stay unset for the same reason.
