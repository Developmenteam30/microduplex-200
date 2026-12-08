# Compression research

No compression was implemented. No quality score below is a measurement. Each row is an engineering judgement about whether the method can even move a 7.7B-class dual-stream teacher toward a package under 200,000,000 bytes.

The published bundled Mimi file is 384,644,900 bytes. Any plan that ships that file unchanged has already missed the limit before the language model is counted.

Int4 Moshi (`model.q4.safetensors`, 4,805,545,317 bytes) plus that codec remains many times over the limit. The Moshi FAQ also says going past 4-bit quantisation hurt quality sharply, and that an 8 GB GPU still cannot run the model. Arithmetic, not a student design:

- 200 MB at 1 byte per parameter is 200 million parameters.
- 200 MB at 2 bytes per parameter is 100 million parameters.
- Those ceilings include the codec, embeddings, and any runtime assets that count as neural files.

A ceiling is not evidence that a model of that size can hold duplex timing.

## Comparison

| Approach | Expected benefit | Quality risks | Difficulty | Dual-stream fit | Streaming latency | Mobile RAM | GPU training |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Knowledge distillation | A new student can be supervised by teacher audio codes, text, or waveforms. This is the method that can change the parameter count. | Timing of interruptions, overlap, and backchannels may disappear even when word content survives. Hindi and Hinglish can diverge. | High. Needs a target definition, a student, and a training loop. | Possible if each stream has its own target. Not automatic. | Depends entirely on the student frame rate and step cost. | Depends on the student. | Yes. The teacher must run, and the student must train. |
| LoRA fine-tuning | Adapts the existing teacher with the published moshi-finetune path. | Does not reduce inference size when the adapter is merged into the 7B model. A detached adapter still needs the base weights. | Moderate. The repo already specifies rank, data format, and checkpoints. | Native. It trains the same architecture. | Unchanged in any way that helps a phone. | Still the teacher footprint. Reported LoRA training peak is 39.6 GB on one H100. | Yes. |
| Structured pruning | Removes blocks, heads, or codebooks and can reduce compute. | The depth transformer uses different parameters per codebook. Pruning one stream or one codebook can break overlap before average loss shows it. | High. Recovery training is part of the method, not an optional extra. | Unknown. Must be tested per stream. | Could fall if the step becomes cheaper. Could rise if sparsity is a poor mobile kernel. | Could fall after the sparse model is actually smaller. | Yes, for any recovery pass worth trusting. |
| Weight sharing | Ties layers or ties the two directions of the depth stack. | The user stream and the model stream are not the same prediction problem. Sharing them can erase turn-taking. | High. | Risky. The architecture's value is that the streams stay distinct. | Unknown until the shared step is timed. | Could fall if parameters are truly tied. | Likely, to relearn the tied model. |
| INT8 quantisation | About half the storage of fp16. Moshi already publishes experimental PyTorch q8 and MLX q8 files. | The FAQ says official PyTorch quantisation is unsupported. q8 files are still about 8.0 GB and 8.2 GB. | Medium for the teacher, unknown for a new student. | The streams survive only if the quantised teacher still duplexes. Not measured here. | Kernel-dependent. A slow int8 kernel can miss 80 ms frames. | Lower than bf16, still far above a mid-range phone if the teacher is the model being quantised. | Calibration or quantisation-aware training usually needs a GPU. The published q8 files already exist and still miss the size target. |
| INT4 quantisation | Moshi's MLX q4 file is the smallest language-model file found, at 4.81 GB. | FAQ: further than 4 bits damaged quality sharply, and this size still does not run on 8 GB. | Medium for Moshi MLX, unknown for Human-1. No Human-1 int4 file was published in the tree. | Same caveat as int8. | Same kernel caveat. | 4.81 GB plus codec and cache does not fit this Mac, per the FAQ, and does not fit the package limit. | Not required to download an existing q4 file. Required if we quantise a new student. |
| Audio codec compression | Required research, because Mimi's published file exceeds the whole budget. Fewer codebooks or a smaller decoder could also cut the language-model step. | Reconstruction quality, speaker identity, and the semantic first codebook can all degrade. A changed frame rate breaks the teacher's time base. | High. | Both speakers need the same clock. A codec that is causal on one stream and offline on the other is not duplex. | Frame size is part of latency. Mimi's 80 ms is already half of Moshi's theoretical 160 ms. | Encoder and decoder state sit in RAM on every frame. | A new codec needs training. Quantising the current codec might not. Neither has been measured. |
| Student architecture redesign | The only listed route that starts from the 200 MB budget instead of from 7.7B parameters. | Nothing in the teacher papers says a reduced temporal depth keeps interruptions. This is the central unproven claim of the project. | Highest. | Has to be designed in. A cascaded ASR and TTS redesign fails the project rule even if it is small. | This is where the latency budget has to be drawn. | This is where the RAM budget has to be drawn. | Yes, once a design exists. |

## Different internal audio representations

Teacher supervision can cross a representation boundary. The teacher can emit waveforms or Mimi codes, and a student can consume mel frames, a smaller codec, or its own latent. That requires a defined loss between those spaces. It is not true that the student must contain Mimi, and it is not true that the student can ignore Mimi's frame clock and still learn Moshi's delays.

The shared bundled Mimi file means Moshi and Human-1 can, in principle, supervise the same audio-code targets. Their text tokenizers cannot. A Hinglish student has no published token target from either teacher.

Reducing transformer width, depth, or codebook count is not accepted as proof that duplex behaviour remains. MD-002 has to state the student contract before any of these methods are tried.
