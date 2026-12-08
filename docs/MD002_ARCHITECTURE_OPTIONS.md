# MD-002 architecture options

Date: 2026-12-02. This note chooses a student shape. It does not train one, and it does not claim the shape already speaks Hindi, English, or Hinglish in full duplex.

The package limit remains 200,000,000 bytes. MD-001 measured the bundled Mimi file at 384,644,900 bytes, so that file cannot ship.

The student is a dual-stream model. At each frame it reads the user and writes the companion. It is not a stack of ASR, a text LLM, and TTS.

## Option A — compress Mimi

Keep Mimi's 24 kHz, 12.5 Hz, 8×2048 interface and make the weights smaller.

| | |
| --- | --- |
| Advantages | The discrete interface could stay aligned with Moshi and Human-1 if codebook indices do not change. Both teachers already share one Mimi blob. Streaming is already causal in the Moshi paper. |
| Disadvantages | No compressed Mimi package was measured here. Int8 of the published 96.2M parameter count is only 96,200,000 bytes by arithmetic, before a language model. That is half the budget. Int4 arithmetic is 48,100,000 bytes and has no quality result. A smaller encoder or decoder is a new model, not a compressed copy of the 384,644,900 byte file. |
| Unknowns | Quantised reconstruction for Hindi, English, and Hinglish. Whether int8 kernels exist for the causal SEANet and bottleneck transformers on Android and iOS. |
| Risks | Weight quantisation can move codebook usage even when the tables stay. A retrained small Mimi will not emit the teacher's token ids. |
| Licence | Mimi weights are CC-BY-4.0. A compressed derivative still needs attribution. Shipping the original file is impossible on size grounds. |
| Training | Quantisation-only might avoid a full retrain and still needs a GPU to measure. Distilling a smaller SEANet is a training job. This Mac cannot do either. |
| Mobile | Even a successful int8 Mimi leaves too little room for a second network that has to run every 80 ms. Not feasible as a complete package on current evidence. |

## Option B — replace Mimi with a published codec

Take an existing checkpoint as the student codec. The comparison is in `docs/MD002_CODEC_RESEARCH.md`. None of the inspected files is acceptable to ship.

| | |
| --- | --- |
| Advantages | EnCodec shows a causal 24 kHz codec can be about 23.3M parameters. FocalCodec-Stream shows causal distillation can produce an 80 ms streaming codec. SNAC shows a speech codec near 19.8M parameters. Those are existence results for pieces of the problem, not for the whole problem. |
| Disadvantages | NanoCodec's published `.nemo` file is 423,311,360 bytes and its encoder is non-causal. FocalCodec-Stream's causal checkpoint is 995,981,096 bytes. EnCodec's safetensors file is 93,119,608 bytes, but its frame rate is 75 Hz, six times the teacher clock. SNAC's README does not establish a causal encoder. |
| Unknowns | Hindi and Hinglish reconstruction for every candidate. Mobile real-time encode plus decode plus a second stream. Commercial terms for NVIDIA's model licence beyond the card's summary. |
| Risks | Adopting a 50 Hz or 75 Hz codec multiplies the language-model steps and can miss the duplex timing the teachers learned at 12.5 Hz. Adopting a non-causal encoder means the user audio is not actually streaming. |
| Licence | Mixed, and several weight terms are not clean enough to adopt. See the codec note. |
| Training | Using a frozen public codec avoids codec training and still requires student-LM training on a GPU. It does not avoid the size problem when the checkpoint itself is over 200 MB. |
| Mobile | Not shown. A codec file that already exceeds 200 MB cannot be the mobile package. |

## Option C — co-design a small codec and a dual-stream student

Train a new causal codec whose frame clock matches the teachers, then train the dual-stream transformer on that codec's own codes. Do this iteratively: freeze the codec before the dialogue model, rather than updating both losses in one job.

| | |
| --- | --- |
| Advantages | The size cap can include encoder, decoder, and transformer together. The 12.5 Hz / 80 ms grid can stay, so teacher timing still lines up in time even though token ids do not. One codebook stack is designed for the budget instead of inherited. |
| Disadvantages | No public result shows a causal 12.5 Hz codec at the 32M-parameter codec cap below. Mimi needed 96.2M parameters for that frame rate. NanoCodec used 62M parameters and still kept a non-causal encoder. The codec cap may be too small. |
| Unknowns | Reconstruction quality. Whether four codebooks are enough. Whether a dialogue model of about 36M temporal parameters can keep interruptions. Hinglish supervision does not exist in either teacher. |
| Risks | Iterative training can lock in a bad codec. Joint training is more expensive and can destabilise both models. A codec that matches the clock can still be a poor semantic target. |
| Licence | A codec trained from data the project has rights to does not require shipping Mimi or NanoCodec weights. Using either teacher as a waveform or feature supervisor can still raise CC-BY or NVIDIA-licence questions. Those questions stay open. |
| Training | Two GPU stages. Codec first, dialogue model second. Memory and duration are not estimated as hours. The published Moshi LoRA figure is not the student budget. This Mac is not the training machine. |
| Mobile | The intended shipment is the int8 cap in `configs/student_budget.yaml`, 107,000,000 theoretical bytes. That is room for weights, not a measured frame time. KV cache for a long call is extra RAM and is outside the 200 MB weight limit. |

## Recommendation

Use option C, iterative, not joint. Do not ship Mimi, NanoCodec, EnCodec, SNAC, or FocalCodec-Stream as the student codec.

The next experiment, if approved, is a codec-only reconstruction test at this budget. It is not approved by this document and it is not started.

## Student interface

This is the contract a later model has to implement. Channel roles are our convention. They deliberately disagree with any unread assumption that the left channel is the model, because Moshi's fine-tune notes and Human-1's examples disagree with each other.

1. User audio. Mono PCM at 24,000 Hz enters a causal encoder. The encoder emits `K` codebook ids per frame and may not read future samples.
2. Companion audio. The decoder is causal and emits 24,000 Hz mono from the companion codebook ids. The decoder is the vocoder. A second neural vocoder is not in the budget.
3. Time base. One frame is 1,920 samples, 80 ms, 12.5 Hz. The same grid covers user codes, companion codes, text, and event labels. Companion acoustic codes are delayed by one frame relative to the predicted text token, matching the teacher delay of one frame as a time offset, not as shared ids.
4. Speakers. `speaker_a` is the user and file channel 0. `speaker_b` is the companion and file channel 1. Both streams exist at every frame, including silence.
5. Streaming state. Causal convolution buffers plus a bounded attention cache. The cache length is not chosen here. A fixed cache that stops the call, which is how Moshi's MLX and Rust servers are documented, fails the thirty-minute requirement.
6. Interruption. A frame label is true when user activity starts while the companion stream is active. The companion's later frames are trained to yield. Detection time and time-to-yield stay metrics, not filled scores.
7. Backchannels. Manifest backchannel intervals become companion-active frames while the user stream stays active. They are not a separate TTS prompt.
8. Overlap. Manifest overlap intervals mark frames where both streams are active. Overlap is a time span, not a claim that a silence token exists.
9. Language. Each frame can carry `hindi`, `english`, `hinglish`, or a code-switch marker. The text stream uses a new tokenizer. Moshi's English SentencePiece and Human-1's Hindi SentencePiece are not loaded.
10. Dialogue context. The temporal transformer reads both streams at the current frame and a bounded history. History length is an open RAM measurement. It is not Moshi's 3,000-step context by default.

`K` is 4 in the budget example, against the teachers' 8. That number is a cap for the depth stack, not a quality result. Codebook width is capped so the quantizer tables stay inside 2,000,000 parameters. An example that fits is 4 tables × 1,024 entries × 256 dimensions = 1,048,576 parameters. A second example, 4 × 2,048 × 128, is the same count. Neither example has been trained.
