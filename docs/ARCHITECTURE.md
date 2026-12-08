# Architecture notes

Sources for the teacher architecture are the Moshi paper (https://arxiv.org/html/2410.00037), the Moshi README (https://github.com/kyutai-labs/moshi), and the Human-1 model card (https://huggingface.co/VoiceArena/Human-1). This file separates those sources from later student ideas.

## What Moshi computes

Moshi is a multi-stream speech-to-speech Transformer. It does not wait for a turn boundary.

At each 12.5 Hz frame the depth stack predicts Moshi's own text token and Moshi's audio codebooks. User audio codes are inputs, not samples the model is required to invent. The paper's Figure 4 shows the user tokens above a dashed line being fed in, while Moshi tokens are sampled. Human-1 describes the same layout as 17 parallel streams: 1 text stream, 8 model audio streams, and 8 user audio streams.

The temporal transformer carries context across frames. The depth transformer then models dependencies inside one frame, codebook by codebook. The paper's Table 1 gives:

| Block | Dimension | MLP | Heads | Layers |
| --- | --- | --- | --- | --- |
| Temporal transformer (Helium initialisation) | 4096 | 11264 | 32 | 32 |
| Depth transformer | 1024 | 4096 | 16 | 6 |

Helium is a 7B-parameter English text model. "7B" in the paper and README refers to that temporal backbone, not to a separately published total of every tensor. Human-1's Hugging Face safetensors metadata reports 7,687,729,152 parameters for its fp32 checkpoint.

Text is an "inner monologue": time-aligned tokens for Moshi's own speech, used as a prefix to the semantic audio codes. The user stream is not transcribed inside the model. The paper says English conversational speech is about 65% padding on that text stream. The Human-1 card reports about 75% padding for Hindi.

Acoustic delay in the fine-tuning column of Table 1 is 1 frame. At 12.5 Hz that is 80 ms. The README adds the 80 ms codec frame and calls the theoretical latency 160 ms, with a practical figure as low as 200 ms on an L4 GPU. Those are Kyutai's reported figures, not measurements from this Mac.

Context for the dialogue model is 3,000 steps, described as about 4 minutes, in Table 1. The FAQ says the MLX and Rust runtimes keep a fixed buffer and stop speaking after about 5 minutes. The PyTorch runtime is described as able to continue, with quality expected to degrade because there is no attention sink.

## Mimi

Mimi is a causal SEANet-style codec with residual vector quantisation and a causal transformer on each side of the quantiser. The paper states:

- 24 kHz mono input.
- Strides `(4, 5, 6, 8)` plus a final stride-2 convolution, producing 12.5 frames per second.
- Latent dimension 512.
- 8 codebooks, 2,048 entries each, 1.1 kbps.
- First codebook distilled toward WavLM so it carries semantic information.
- Adversarial training with feature matching.
- 80 ms initial frame.

The Hugging Face card for `kyutai/mimi` lists 96.2M parameters. That hub file is not byte-identical to the codec file shipped inside the dialogue checkpoints. See `research/codec/mimi.py`.

## Human-1 changes

Human-1 starts from `kyutai/moshiko-pytorch-bf16`. The card says the Mimi codec stays frozen and three text-vocabulary tensors are reinitialised: `text_emb`, `depformer.emb.0`, and `text_linear`. The replacement tokenizer is a 32,000-piece Hindi SentencePiece model. The English and Hindi SentencePiece files have different LFS hashes, so token ids are not a shared target.

## What this does not decide

No student depth, codebook count, or runtime is selected. A smaller transformer is not assumed to keep duplex behaviour. A student that uses another audio representation needs an explicit map from teacher codes or waveforms onto that representation.
