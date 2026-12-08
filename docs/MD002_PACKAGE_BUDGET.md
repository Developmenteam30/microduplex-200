# MD-002 package budget

The limit is unchanged: every neural weight and required neural asset together must stay strictly under 200,000,000 bytes.

`configs/student_budget.yaml` is a design cap for an int8 shipment. `research/architecture/budget.py` adds it up. The total is 107,000,000 theoretical bytes. No student file exists, so this is not a measured package size.

## Precision

Int8 in this budget means one stored byte per parameter, with no packing gain and no container overhead. That is an assumption used to set a cap.

| Precision for the same 87,000,000 parameters | Arithmetic bytes | Plus 20,000,000 byte reserve | Accepted as the shipment plan |
| --- | --- | --- | --- |
| int8 | 87,000,000 | 107,000,000 | Yes, as a cap. |
| int4, half a byte | 43,500,000 | 63,500,000 | Not the plan. No int4 quality evidence. |
| fp16, two bytes | 174,000,000 | 194,000,000 | No. The margin under 200 MB is 6,000,000 bytes, smaller than a modest file header. |
| fp32, four bytes | 348,000,000 | 368,000,000 | No. Already over the limit before the reserve. |

Measured files for comparison, not part of the student total:

| File | Bytes | Source |
| --- | --- | --- |
| Bundled Mimi | 384,644,900 | MD-001 Hugging Face tree listing |
| EnCodec 24 kHz `model.safetensors` | 93,119,608 | HF tree API, 2026-12-02 |
| NanoCodec `.nemo` | 423,311,360 | HF tree API |
| FocalCodec-Stream 4k causal | 995,981,096 | HF tree API |
| SNAC 24 kHz `pytorch_model.bin` | 79,488,254 | HF tree API |

## Allocations

All figures are caps. A later checkpoint may use less. It may not use more without a new decision that still sums to under 200,000,000 bytes.

| Block | Parameters | Int8 bytes | What the cap is for |
| --- | --- | --- | --- |
| Audio encoder | 15,000,000 | 15,000,000 | Causal 24 kHz to 12.5 Hz encoder. |
| Audio decoder | 15,000,000 | 15,000,000 | Causal decoder. This is the vocoder. |
| Quantizer tables | 2,000,000 | 2,000,000 | Codebook embeddings. Example that fits: 4 × 1,024 × 256 = 1,048,576. |
| Temporal transformer | 36,000,000 | 36,000,000 | Dual-stream time model. |
| Depth transformer | 6,000,000 | 6,000,000 | Per-frame codebook model for 4 codes, not 8. |
| Embeddings | 6,000,000 | 6,000,000 | Text and audio input embeddings, including the user stream. |
| Output heads | 6,000,000 | 6,000,000 | Untied projections. Tying them would spend less, not more. |
| Language conditioning | 1,000,000 | 1,000,000 | Language and code-switch embeddings. |
| Reserve | 0 | 20,000,000 | Headers, padding, and tables that are not parameters. |
| Total | 87,000,000 | 107,000,000 | Theoretical. |

## Example that fits inside the transformer cap

This is arithmetic, not a trained configuration.

Temporal model: dimension 512, 10 layers, gated feed-forward width 1,280.

- Attention projections per layer: 4 × 512 × 512 = 1,048,576.
- Gated feed-forward per layer: 3 × 512 × 1,280 = 1,966,080.
- Ten layers: about 30.1M parameters, under the 36M cap. Norms and positional tables have to fit in the remainder.

Depth model: dimension 256, 4 layers, feed-forward width 768.

- Per layer: 4 × 256 × 256 + 3 × 256 × 768 = 851,968.
- Four layers: about 3.4M, under the 6M cap.

Codec: 15M + 15M is larger than half of EnCodec's measured 23.3M full model and much smaller than Mimi's 96.2M. It is not evidence that 12.5 Hz reconstruction will succeed. It is the most the package can give the codec while keeping a dialogue model.

## What is outside the 200 MB

Runtime memory is not part of the package limit and is still a phone constraint. The attention cache, convolution state, and audio buffers are unmeasured. At 12.5 Hz, four minutes is 3,000 frames, which is Moshi's documented context order of magnitude. Thirty minutes is 22,500 frames. Full attention over 22,500 frames is not assumed to fit a mid-range phone. The interface requires a bounded cache. The bound is not selected, because selecting it without a RAM measurement would be a fake performance claim.

SentencePiece files are not in the neural total if they stay ordinary tokenizer models. A neural vocoder beyond the decoder would have to be added to the table and would have to fit under the limit. None is planned.
