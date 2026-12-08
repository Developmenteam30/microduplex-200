# MD-013 teacher supervision

No teacher was downloaded and no teacher was executed. The distillation weight remains 0.

`configs/models.yaml` lists Moshiko PyTorch bf16 weights at 15,375,500,136 bytes and Human-1 weights at 30,750,958,336 bytes. Both exceed this machine's 8,589,934,592 bytes of RAM. A resident load was not attempted.

A future teacher has to supply, where its own data supports them: a user-side representation, a companion waveform, timing, activity, turn control, overlap, interruption, and backchannel marks. Missing marks stay masked. They are not filled with a negative class.

Codec rule, unchanged: Mimi ids are not EnCodec ids. The check that compares those names still raises. Hard acoustic targets are ids from the frozen student EnCodec checkpoint.

Conversion, when a teacher is later approved:

1. Teacher weights stay in their own store.
2. Teacher execution stays in its own environment.
3. Cached teacher outputs stay separate from student targets.
4. A teacher waveform is resampled to 24,000 Hz and encoded with the frozen EnCodec 24 kHz 6 kbps checkpoint. Those eight codebook ids are the student targets.
5. One 80 ms teacher frame spans six 13.333 ms EnCodec frames. That ratio is time, not a token-id map.
6. A soft hidden target must already have shape `[batch, time, 256]`. Candidate C has no projection. A 512-wide tensor was rejected by the loss.
7. Alignment and provenance metadata sit beside the token file, not inside it.

The companion that ships still runs offline: frozen EnCodec plus Candidate C. Teacher inference is not part of that package.
