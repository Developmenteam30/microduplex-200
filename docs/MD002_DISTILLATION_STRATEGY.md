# MD-002 distillation strategy

Teachers remain Moshi for English duplex behaviour and Human-1 for Hindi duplex behaviour. Neither checkpoint is downloaded in this phase. Their Mimi token ids are not the student's training targets.

## Why teacher tokens do not transfer directly

Moshi and Human-1 share one Mimi file, so their audio ids mean the same thing only while that quantizer is the decoder. The student codec is a new quantizer with a different codebook count. An id `17` in teacher codebook 3 is not id `17` in the student. Copying those integers would train the student to predict a different codec's symbols.

Text ids also do not transfer. The two SentencePiece files differ, and Human-1 reinitialised the text embeddings. Hinglish has no teacher tokenizer.

What can transfer is behaviour observed in time: waveforms, activity, interruptions, and transcribed words after they are retokenized with the student's own tokenizer.

## Signals

| Signal | Teacher side | Student target | Direct token copy |
| --- | --- | --- | --- |
| Audio tokens | Mimi ids at 12.5 Hz | None. The student predicts its own codes. | No |
| Waveform | Teacher companion audio, and the recorded user audio | Spectral or feature loss on the student decoder, after the codec exists | No |
| Semantic features | Mimi's first codebook was trained toward WavLM. Those features can supervise a projection from the student encoder. | A loss in feature space, with a learned map | No |
| Timing | One teacher frame is 80 ms, with one frame of acoustic delay at the fine-tune stage | The same 80 ms grid and the same one-frame delay | The delay is a shift, not an id |
| Turn-taking | Voice activity on the two teacher streams | Frames of user activity, companion activity, and yield | No |
| Intermediate LM features | Temporal states are 4,096 wide | A projection into the student width, only if a later run loads the teacher | No |
| Text | Decode teacher text to a string | Encode that string with the new tokenizer. Drop it when the languages do not match. | No |
| Interruption and overlap | Manifest intervals, or activity derived from the two audio streams | Frame labels on the shared grid | No |
| Backchannel | Short companion activity while the user continues | Those frames in the companion stream | No |

Human-1 can supervise Hindi slices. Moshi can supervise English slices. A Hinglish slice has no matching teacher. It needs recordings and a label policy that this phase does not invent.

## How the two stages use the teachers

Stage 1, codec. Train the causal codec to reconstruct speech, then optionally distill features from a frozen Mimi encoder. Reconstruction does not require the dialogue model. Feature distillation requires loading Mimi later, on a machine that can hold it, and is a separate approval. If that approval is refused, stage 1 still has a waveform loss. It will not have teacher token ids either way.

Stage 2, dialogue model. Freeze the student codec. Encode both speakers with it. Train the dual-stream transformer to predict the companion's student codes and the retokenized text, conditioned on the user's student codes. Teacher waveforms are used to build those codes and to score timing. They are not a second codec inside the package.

Run the teachers only if a later approval allows the download and a GPU. Until then, no loss is implemented.

## Alignment rules

- Resample teacher audio to 24,000 Hz before framing. Do not mix NanoCodec's 22,050 Hz grid into this contract.
- Frame index `t` is samples `[1920t, 1920t+1920)`.
- User codes at frame `t` are inputs. Companion codes at frame `t` are targets for the delayed acoustic head.
- Overlap, interruption, and backchannel labels snap to that frame index by time. A label that ends past the audio duration is already rejected by the MD-001 validator.
- Channel 0 is the user and channel 1 is the companion in student data, even when a teacher corpus used the opposite layout. A conversion has to be explicit.

## Training complexity

Iterative training is the chosen schedule because a joint codec-and-LM loss can move the token meanings while the LM is learning them. The cost is a second training job and the risk that the frozen codec is the wrong target.

No GPU count, step count, or wall-clock time is stated. The only published memory figures we have are for the teachers, not for this student: about 24 GB for official Moshi PyTorch inference, and 39.6 GB peak for the published Moshi LoRA example on one H100. Student training memory is unknown. It is not small merely because the student cap is 87M parameters. Optimizer state can still exceed a laptop.

## What would falsify this strategy

- A 15M+15M causal codec at 12.5 Hz cannot produce intelligible Hindi, English, and Hinglish speech.
- Teacher timing, once placed on the 80 ms grid, does not predict student turn-taking any better than a turn-based baseline.
- Int8 weights at this cap miss the duplex checks even when fp32 research weights pass them. The shipment plan is int8, so an fp32-only success is not enough.
