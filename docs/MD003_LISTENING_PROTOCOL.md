# MD-003 listening protocol

No scores are filled in. A codec is not frozen from this page.

## Raters

At least 20 listeners who can judge the language being tested. Hindi items need Hindi listeners. English items need English listeners. Hinglish items need listeners who use both in the same sentence. The same person may sit for more than one language if that is true of them.

## Material

For each language, at least 30 pairs. Each pair is the original waveform and the codec reconstruction of that same waveform, same duration, 24 kHz. Pairs are blind: the listener is not told which system produced the reconstruction. Items include short turns, overlap, and a short backchannel, because those are the sounds the later dialogue model has to keep.

The source recordings need an approved consent status in the manifest. This repository does not contain them.

## Scales

Listeners mark each reconstruction:

| Question | Pass condition |
| --- | --- |
| Intelligibility | Words can be repeated without a systematic miss. |
| Content | No missing or replaced phrase relative to the original. |
| Prosody | Stress and melody are not flattened or scrambled enough to change the utterance. |
| Speaker | The voice is still recognisably the same speaker. |

A language passes only if a majority of its items pass all four marks. The codec passes only if Hindi, English, and Hinglish each pass. One language carrying the other two is a failure.

## Record

Write the counts, not a prose impression, into the MD-003 report under `human_listening`. Until that block exists, `human_listening_passed` stays false.
