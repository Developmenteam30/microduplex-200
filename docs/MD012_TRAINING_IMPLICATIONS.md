# MD-012 training implications

Training is not authorized. The MD-010 verdict remains `TRAINING_BLOCKED`. The project hold remains. There is no approved two-channel conversational corpus, no Hinglish corpus, no overlap labels, no interruption labels, no backchannel labels, and no teacher checkpoint. FLEURS Hindi and English on disk are read speech.

If a later review opens training, candidate C is the shape this milestone names. The joint loss already expects eight codebook targets, two activity masks, and a four-way turn target. C still emits those tensors, so the loss does not need a new head layout. The depth path is still teacher-forced, one book at a time.

What C changes for a future run is capacity and checkpoint size. C has 3,982,720 parameters against B's 8,641,408 and d1's 26,114,816. The depth stack is narrower than d1, so the residual detail of the eight books has less width. That can matter for overlap and interruption, and this review has no trained evidence either way. B keeps the d1 depth stack and was not selected because its context-1200 tail still leaves the hop under the 4-thread schedule.

A C checkpoint in FP32 is the dialogue weight bytes inside the 109,102,409-byte package, codec included. That leaves 90,897,591 bytes under the 200,000,000 limit. FP16 and int8 were not shown to be faster here, so they are not part of the selection.

Context 1200 still fits the KV cache: 4,923,392 bytes for C in FP32. The codec clock stays 75 Hz and 320 samples. Distillation, if it is ever approved, still has to come from EnCodec ids of a waveform, not from another codec's ids.

Choosing C does not create the missing recordings. A smaller model does not remove the need for consented two-channel audio.
