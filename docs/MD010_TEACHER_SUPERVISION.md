# MD-010 teacher supervision

Moshi is the candidate English duplex teacher. No Moshi file, no Mimi file, and no Human-1 file was downloaded.

Hard acoustic targets are the ids from the frozen EnCodec 24 kHz 6 kbps encoder. A later run that is allowed to load a teacher would decode or use the teacher waveform, resample to 24 kHz, and encode that waveform with this frozen checkpoint. Those EnCodec ids are the cross-entropy targets.

Mimi ids and EnCodec ids are different symbols. `assert_same_codec_ids` rejects a Mimi-to-EnCodec id loss. One Moshi frame is 80 ms. One EnCodec frame is 13.333 ms. That span is 6 EnCodec frames. The alignment is time. It is not an id lookup.

Optional distillation is a masked mean-squared error between hidden tensors that already share d1's 512-wide shape. d1 has no extra projection. The default distillation weight is 0.0, so a missing teacher tensor adds nothing. Hinglish has no teacher in this design. Distillation does not replace overlap, interruption, or backchannel labels.
