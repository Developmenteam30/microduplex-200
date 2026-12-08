# MD-020 voice interaction engine

Each tick is one 13.333 ms frame, 320 samples at 24 kHz.

The input queue and the output queue are independent. A full input queue drops the oldest frame. An empty output pull counts an underrun. Activity is the peak absolute sample in the frame. That detector is a threshold, not a neural model.

The scheduler does not close the microphone flag because the companion has pending audio. If the user is active and the preset yields, pending companion frames are cancelled on that tick. If yielding is off, the same tick is marked overlap and both timelines stay active. A backchannel is a short planned burst on a timer while the user is active. A pause is an idle tick. None of these events come from Candidate C logits.

Four different claims stay separate:

| Claim | This session |
| --- | --- |
| Full-duplex audio transport | The two timelines advance on the same tick |
| Full-duplex scheduling | Input stays open and barge-in clears pending output |
| Full-duplex neural generation | No. The model is untrained |
| Conversational full-duplex | No. No listener and no trained behavior |

The live microphone was not opened. `mac_audio.py` can capture on this Mac, and that path still feeds d1, not this Candidate C session.
