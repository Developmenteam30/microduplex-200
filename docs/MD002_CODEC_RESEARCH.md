# MD-002 codec research

Date: 2026-12-02. No codec weights were downloaded. File sizes and parameter totals come from Hugging Face model metadata. Behaviour claims come from the authors' README or model card. Nothing here was remeasured on this Mac.

The question is whether any published codec can replace the 384,644,900 byte Mimi file inside a package that must stay under 200,000,000 bytes and still stream both directions. The answer from the files inspected is no.

## What "streaming" requires

The encoder and the decoder both have to be causal. A causal decoder with a non-causal encoder can reconstruct a finished recording and still cannot listen while the companion is speaking. Hindi, English, and Hinglish quality is unmet for every row below: none of the cards inspected report that trio.

## Candidates

| Codec | What was verified | Streaming | Size evidence | Why it is not the shipped student codec |
| --- | --- | --- | --- | --- |
| Mimi | 24 kHz, 12.5 Hz, 8×2048, 1.1 kbps, causal, 96.2M parameters. Sources: Moshi paper and the `kyutai/mimi` card. | Causal encoder and decoder. 80 ms frame. | Bundled file 384,644,900 bytes. | The file is over the whole budget. |
| EnCodec 24 kHz | GitHub README: causal mono 24 kHz model; 1.5–24 kbps uses 2, 4, 8, 16, or 32 codebooks of 1,024. HF safetensors total 23,273,218 parameters. | Causal, per the official README. Frame rate is 75 Hz, because 8 codebooks × 10 bits × 75 Hz = 6 kbps, matching the README's 6 kbps setting. | `model.safetensors` is 93,119,608 bytes. | Under 200 MB alone, at 75 Hz. A dual-stream transformer would take six times as many steps as Moshi. Code licence is MIT per the GitHub README. The HF API returned no licence field for the checkpoint, so the weight terms are not confirmed. No Hindi or Hinglish result was found. |
| NanoCodec 1.78 kbps | NVIDIA card: 22,050 Hz, 12.5 fps, 13 codebooks, 2,016 entries, 62M parameters. Trained on 28.7k hours across 105 languages. Card summary says commercial and non-commercial use under the NVIDIA Open Model License. | The same card says the encoder is non-causal and the HiFi-GAN decoder is causal. | `.nemo` file 423,311,360 bytes. | File is over 200 MB. Encoder does not meet streaming listen. 13 depth steps per frame is heavier than Mimi's 8. The licence PDF was not reviewed clause by clause. Hindi is not broken out from the 105-language mix. The 0.6 kbps variant is explicitly not for general audio. |
| FocalCodec-Stream | Official README: causal checkpoints, 16 kHz in, 24 kHz out, 50 Hz, one codebook, 0.55–0.80 kbps, 80 ms, Libri-Light. Code and HF card licence: Apache-2.0. Paper: causal distillation from WavLM. | Authors mark the causal checkpoints as streaming. | `focalcodec_50hz_4k_causal` safetensors total 248,985,242 parameters and file 995,981,096 bytes. The 2k causal file is 996,185,892 bytes. | About 996 MB. Int8 arithmetic on 249M parameters is about 249 MB, still over the whole budget before a dialogue model. 50 Hz is four times the teacher clock. Training speech is English Libri data. |
| SNAC 24 kHz | Official README: 0.98 kbps, 24 kHz, 19.8M parameters, speech. HF API licence field: MIT. Weights file 79,488,254 bytes. Codes are a list of sequences at several rates. | The README does not say the encoder is causal. The implementation note says modules are adapted from DAC. | 79,488,254 bytes. | Small enough to be interesting and not shown to be a streaming duplex codec. Multi-rate codes do not sit on one 80 ms duplex grid. No Hindi or Hinglish result in the README. |
| BigCodec | Paper: 159M parameters in the VQ-VAE, 1.04 kbps. arXiv licence marker CC-BY-SA-4.0. The paper's comparison table lists EnCodec at 14M, which does not match the 23,273,218 HF count. | Causality was not established in the sections read. The rate formula uses 16 kHz audio. | Parameter count is larger than Mimi. A weight file was not sized. | Too large, share-alike paper terms, and not shown to stream. The EnCodec 14M versus 23.3M disagreement is left standing. |

## Compressing Mimi specifically

Codec distillation, a smaller SEANet, fewer bottleneck layers, and quantisation are all ways to seek a smaller Mimi. They are not a file we have.

- Keeping the published codebooks and only quantising weights could, in principle, preserve token ids. That was not tested. The honest size estimate at one byte per parameter is 96.2 MB for 96.2M parameters, plus quantisation metadata. No int8 file was listed in the MD-001 tree inspection.
- Changing depth, width, or codebook count creates new ids. Teacher tokens then cannot be reused. That path is co-design, even if the architecture is still called Mimi.
- The Moshi paper already distils WavLM into Mimi's first codebook. Distilling Mimi again into a smaller causal student is plausible research and has no result here.
- Streaming survives only if the student convolutions and attention stay causal. Quantisation does not prove that by itself.

## Licence notes for a replacement

- EnCodec code: MIT, stated in the repository README. Checkpoint licence: unconfirmed in the API response.
- NanoCodec: NVIDIA Open Model License. The model card says commercial and non-commercial use are allowed. That is the card's summary, not a review of the PDF.
- FocalCodec-Stream: Apache-2.0 on the code repository and on the HF card that was queried.
- SNAC: MIT on the HF API licence field and a MIT-style README release. Weight file not downloaded.
- BigCodec paper page carries a CC-BY-SA-4.0 marker. Share-alike is a poor fit for a proprietary student if the weights are a derivative. The model was not adopted.
- Mimi: CC-BY-4.0.

No row has a published Hindi, English, and Hinglish evaluation. No row has a measured Android or iOS duplex session.

## What the public record does support

A causal codec at roughly EnCodec's 23M parameters exists, at 75 Hz. A causal 80 ms codec exists, at FocalCodec's 249M parameters and 50 Hz. A 12.5 Hz codec exists, Mimi at 96.2M parameters and NanoCodec at 62M parameters, and NanoCodec's encoder is not causal. The combination we need — causal encode and decode, 12.5 Hz, and a codec small enough to leave room for a dialogue model under 200 MB — was not found as a published checkpoint.
