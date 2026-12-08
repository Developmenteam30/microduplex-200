# Human-1 research

Inspection date: 2026-12-02. No Human-1 weights were downloaded. The PDF at `https://storage.googleapis.com/josh-frontend-asset/human-1.pdf` was not fetched. Facts below come from the public model card and the Josh Talks research page.

## Identity

- Card: https://huggingface.co/VoiceArena/Human-1
- The Hugging Face API for `JoshTalksAI/Human-1` returns the same repository id and the same file hashes.
- `https://huggingface.co/joshtalks/Human-1` returned HTTP 401.
- Research page: https://ai.joshtalks.com/research/human-1
- Authors on the card: Bhaskar Singh, Shobhit Banga, Pranav Sharma, Josh Talks.
- Base model on the card: `kyutai/moshiko-pytorch-bf16`.
- Language on the card: Hindi.
- Licence on the card and API: CC-BY-4.0. The repository was not gated in the API response.

## Architecture

The research page calls the dialogue model a 7B-parameter RQ-Transformer with the same 17-stream layout as Moshi: one text stream, eight model audio streams, and eight user audio streams. Mimi stays frozen at 24 kHz, 12.5 Hz, and 1.1 kbps.

The card says the English SentencePiece tokenizer was replaced by a Hindi 32,000-piece SentencePiece model, and that these tensors were reinitialised:

- `text_emb`
- `depformer.emb.0`
- `text_linear`

The Hindi tokenizer file is `tokenizer_hindi.model`, 1,080,022 bytes, LFS oid `a05524805f181f74520be13b407cb00bcea3872398bcd0058d75e40c6bfc13c2`. That is not the Moshi text tokenizer.

The bundled codec file matches Moshi's bundled codec byte for byte in Git and LFS metadata: `tokenizer-e351c8d8-checkpoint125.safetensors`, 384,644,900 bytes, LFS oid `09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50`.

## Size

`model.safetensors` is 30,750,958,336 bytes. The card says the format is fp32 SafeTensors. The API `safetensors` parameter total is 7,687,729,152. The card footer also says "Model size 8B params". The research page says "7B-parameter RQ-Transformer". Those three figures are all published or derived from the file listing. They are not three different measured models. The 8B label is the rounded hub line. The 7B line matches how Moshi names its temporal backbone. The 7,687,729,152 figure is the hub parameter total for this checkpoint.

## Data and training, as reported by Josh Talks

The card and research page describe 26,000 hours of spontaneous two-speaker Hindi conversations from 14,695 speakers, recorded as separate channels. They say this supports turn-taking, overlap, and backchannels without a separate diarisation pass.

Stage 1 on the card: learning rate 3×10⁻⁵, AdamW β1 0.9, β2 0.95, weight decay 0.1, effective batch 64, about one epoch and 10,000 steps, about 13 hours on 8× NVIDIA H100 80GB, bf16 mixed precision. The research page says pre-training converges within 2,000–4,000 steps. Both sentences are on Josh Talks pages and they do not match. The step count is therefore not settled from these two sources.

Stage 2 on the card: about 990 hours, temporal learning rate 2×10⁻⁶, depth learning rate 4×10⁻⁶, checkpoint chosen at step 4,812 with validation loss 3.370. The research page says about 1,000 hours and the same step.

The training corpus was not found as a public download in the pages reviewed. It is not part of the CC-BY-4.0 weight release unless a later source says so. That was not found here.

## Behaviour claims that belong to the authors

These numbers were not reproduced in MD-001.

- Mimi on Hindi, as printed on the card: STOI 0.878, PESQ 2.55.
- Human evaluation: 130 evaluators, 2,125 tasks. Naturalness 4.55 human vs 4.10 model. Clarity 4.05 human vs 3.04 model. Preference on naturalness: human 30.0%, model 3.1%, tie 66.9%.
- Rubric pass rates printed with approximation signs: human-like interaction about 85%, appropriateness about 53%, completion about 42%.
- Turn-taking table at temperature 0.9 is the one they describe as closest to ground truth.

The research page's audio examples put the user on the left channel and the model ("JoshOne") on the right. `moshi-finetune` documents the opposite assignment for Moshi data: left is the model, second channel is the user. The two teachers therefore do not have one documented channel convention.

## Languages outside Hindi

The card says the model was trained primarily on Hindi and that other languages are not guaranteed. It does not claim English or Hinglish. It notes a higher text-padding ratio for Hindi (about 75% versus about 65% in English Moshi) because Devanagari packs more into each token.

No Human-1 int4 or int8 checkpoint was listed in the file tree that was inspected. Quantisation options are unknown. No Core ML, LiteRT, or ONNX Mobile export was documented on the card. Inference instructions use `moshi.server` with separate paths for the language-model weights, the Mimi file, and `tokenizer_hindi.model`.

## Hardware

Training hardware reported by the card is 8× H100 80GB. Inference RAM was not stated. A 30.75 GB fp32 weight file cannot be resident on this 8 GB Mac.
