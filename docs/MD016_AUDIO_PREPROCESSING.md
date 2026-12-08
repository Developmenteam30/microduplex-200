# MD-016 audio preprocessing

`prepare_pair` reads two WAV paths and does not write them. Each side must already be 24 kHz stereo PCM that passes the MD-014 integrity checks: non-empty, not clipped, not silent, not a corrupt header, and the two channels not identical. The two files must have the same frame count and the same sample rate.

A missing companion file is a failure. The function does not copy the user channel into a fake companion channel and it does not invent overlap marks.

The report sets `real_conversation` to false. A tone written by `write_stereo_tone` in a unit test is a fixture, not a conversation.

Target audio for the frozen EnCodec encoder remains 24 kHz. The encoder file is not modified. One synthetic encode is recorded in `reports/md016_synthetic_test_results.json` when the validator runs. That encode is not a training target set.
