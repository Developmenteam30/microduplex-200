# MD-005 evaluation plan

Thresholds in the target column are proposed bars. None has been scored. A desktop pass does not fill the phone column.

The listening bar from MD-003 still applies: at least 20 listeners who use the language being judged, at least 30 pairs per language, majority of items passing intelligibility, content, prosody, and speaker. Hinglish items need listeners who use both languages in the same sentence. That protocol's source recordings are not in the repository.

## Gates

| Gate | Target, not a result | Desktop | Phone |
| --- | --- | --- | --- |
| Hindi intelligibility | MD-003 listening pass on Hindi items | Listener session. Objective scores are extra, not a substitute | Same items through the on-device decoder |
| English intelligibility | MD-003 listening pass on English items | Same | Same |
| Hinglish intelligibility | MD-003 listening pass on Hinglish items | Blocked until Hinglish items exist | Same |
| Two-stream alignment | On a held-out two-channel set, both streams keep the same frame count, and overlap frames match the manifest span within one frame | Token-level check | Repeat on device playout |
| Interruption | Companion playout stops within 80 ms of the interruption decision (two frames of decision plus the rest of the 80 ms budget) | Scripted barge-in on a fixture | Same fixture on Android and on iOS |
| Backchannel timing | Median offset inside ±200 ms of the marked interval, and the user stream stays active | Needs marked backchannels | Same |
| Overlap | Frame-level F1 at least 0.70 against marked overlap | Needs marked overlap | Same |
| First audio | 300 ms from user onset to first companion sample | Measure the codec floor and the model step separately | The 300 ms bar is the phone bar |
| Real-time factor | 0.70 or lower in steady state | Report it and label it desktop | Pass/fail is the phone figure only |
| RAM | 512 MB peak process | Report desktop RSS and do not compare it to the phone bar | Pass/fail |
| CPU or NPU | Completes a frame inside the RTF budget without thermal shutdown over 10 minutes | Profile only | Pass/fail on a mid-range Android device and a mid-range iOS device |
| Battery | At most 15 percent of a full charge for a 30-minute call | Not applicable | Pass/fail |
| Long session | 30 minutes, sliding KV stays at the 16-second cap, no non-finite output, frame counts stay locked | Stability only | Repeat |
| Package size | Built neural bytes strictly under 200,000,000 | File sizes | The shipped archive, not the desktop checkout |

## Failures that already apply

A single-language pass does not cover the other two. A FLEURS reconstruction score does not cover duplex. A desktop RTF does not cover Android or iOS. An empty listening sheet is a fail, as in the codec milestones. Package size fails if any required neural file was left out of the sum.
