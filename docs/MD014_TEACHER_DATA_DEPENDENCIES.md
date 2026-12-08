# MD-014 teacher data dependencies

No teacher was downloaded and no teacher was run. Status: unavailable.

When a teacher is later approved, the supervision file has to carry:

- The input waveform the teacher heard, at a stated sample rate, with the same shared clock as the student channels.
- A companion waveform. Mimi token ids are not EnCodec ids. The companion waveform is resampled to 24,000 Hz and encoded with the frozen EnCodec 24 kHz 6 kbps checkpoint. Those eight codebook ids are the hard targets.
- Timing that maps a teacher frame onto the 13.333 ms student hop. One 80 ms teacher frame spans six student frames. That ratio is time, not a token map.
- Activity, turn, overlap, interruption, and backchannel marks where the teacher data actually has them. A missing mark stays masked.

Provenance for that file is four separate records: teacher weight hash and licence, the execution environment, the cached teacher outputs, and the student EnCodec ids with the alignment table. The student package that ships stays offline and does not include the teacher weights.

The published Moshiko and Human-1 sizes in `configs/models.yaml` are larger than this machine's RAM. They were not fetched. A teacher run on another machine still needs its own approval. It does not replace the missing conversational recordings.
