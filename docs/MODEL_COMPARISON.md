# Model comparison

Status labels: **verified** means a cited source or a file listing from this inspection; **reported** means the teacher's authors published it and MD-001 did not rerun it; **unknown** means the sources inspected do not say.

| Attribute | Moshi | Human-1 |
| --- | --- | --- |
| Architecture | RQ-Transformer. 7B temporal backbone, dim 4096, 32 layers, 32 heads. Depth transformer dim 1024, 6 layers, 16 heads. Two audio streams plus Moshi text. Verified, Moshi paper Table 1 and README. | Same duplex layout, described as a 7B RQ-Transformer on a frozen Mimi codec. Hindi text tensors reinitialised. Verified as a description on the Josh Talks page and model card. Hidden-size equality is inferred from the shared base checkpoint, not from a Human-1 config file opened here. |
| Parameter count | Temporal backbone published as 7B. A summed parameter total for the released safetensors file was not retrieved. The bf16 file is 15,375,500,136 bytes. | Hub safetensors total 7,687,729,152. Card also prints "8B". Research page prints "7B". All three are source statements, not a new count. |
| Audio codec | Mimi, 24 kHz, 12.5 Hz, 8×2048 codes, 1.1 kbps. Bundled file 384,644,900 bytes. Verified. | Same bundled file: identical size, git oid, and LFS oid. Verified from the tree API. Card says Mimi is frozen. |
| Full-duplex support | Architecture is full-duplex in the paper and README. Not demonstrated on this machine. | Claimed by the card, including interruptions, overlap, and backchannels. Not demonstrated on this machine. |
| Hindi | FAQ: not a multilingual model. English only for practical use. | Card language is Hindi. |
| English | Model card language is English. | Not claimed. Card says other languages are not guaranteed. |
| Hinglish | Not claimed. | Not claimed. |
| Streaming support | Causal codec and 160 ms theoretical latency in the README. MLX and Rust runs are documented to stop around five minutes. | Card and research page say real-time duplex streaming through the Moshi server. Five-minute behaviour was not separately documented for Human-1. |
| Fine-tuning options | `moshi-finetune`: LoRA and full fine-tuning, PyTorch, stereo conversation data. Verified from that README. | Authors describe continued pre-training and fine-tuning. A public Human-1 training repository URL was not confirmed. The released weights load through `moshi.server`. |
| Quantisation options | MLX int4, int8, bf16. Rust/Candle int8 and bf16. Experimental PyTorch int8 repos exist, while the FAQ says PyTorch quantisation is not supported. | No quantised weight file was in the inspected tree. Unknown. |
| Mobile runtime | MLX is described for iPhone and Mac, and Rust has a Metal feature. FAQ: M1 and 8 GB GPU are not supported. No measurement here. | No mobile export documented on the card. Unknown. |
| Download size | bf16 LM 15,375,500,136 bytes plus codec 384,644,900 bytes. MLX int4 LM 4,805,545,317 bytes plus the same codec. | fp32 LM 30,750,958,336 bytes plus the same codec and a 1,080,022 byte Hindi tokenizer. |
| Licence | Code: MIT for Python, Apache-2.0 for Rust. Weights: CC-BY-4.0. | Weights: CC-BY-4.0. Built on Moshi, so Moshi attribution remains relevant. Training-audio licence: unknown. |
| GPU requirements | README: about 24 GB GPU for official PyTorch bf16. FAQ: 8 GB is not enough, M1 is not supported. LoRA recipe reports 39.6 GB peak on one H100. | Training reported on 8× H100 80GB. Inference memory not published in the sources used. The weight file alone is 30.75 GB. |

## Distillation compatibility

Verified from file metadata:

- The bundled Mimi checkpoint is the same blob in Moshi and Human-1. Audio codes from that file are a shared representation.
- The text tokenizers are different files. Human-1 reinitialised the text embeddings and the text output projection. Text ids are not a shared target.
- `kyutai/mimi`'s standalone `model.safetensors` is a different blob from the bundled dialogue codec. Using the hub codec and the bundled codec as if they were the same file would be a mistake.

Not compatible without a written rule:

- Channel order. Moshi fine-tuning data uses the left channel for the model. Human-1's example description uses the left channel for the user.
- Hinglish. Neither teacher publishes a Hinglish result.
- A student codec with a different rate, frame size, or codebook count. Teacher codes would need a new alignment. They are not interchangeable by assumption.

A student can be trained against Mimi codes while using a smaller decoder only if that map is defined and measured. MD-001 does not define a working map.

## Size against the 200 MB rule

200 MB is 200,000,000 bytes.

- Bundled Mimi alone is 384,644,900 bytes.
- Smallest listed Moshi language-model file, MLX int4, is 4,805,545,317 bytes.
- Human-1's language-model file is 30,750,958,336 bytes.

None of these teacher packages is a candidate student. Quantising or LoRA-tuning them does not cross under 200 MB.
