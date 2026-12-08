# Moshi research

Inspection date: 2026-12-02. No Moshi weights were downloaded. Sources are the repository README, FAQ, `moshi/LICENSE`, `rust/LICENSE`, the paper HTML, the `kyutai/moshiko-pytorch-bf16` model card, and Hugging Face file metadata.

## Repository

https://github.com/kyutai-labs/moshi

Three inference stacks live in one repo:

- `moshi/`: PyTorch, for research.
- `moshi_mlx/`: MLX, described as on-device inference for iPhone and Mac. The README says it was tested on a MacBook Pro M3.
- `rust/`: production server, with CUDA or Metal features. Includes a Rust Mimi implementation.

Fine-tuning is delegated to https://github.com/kyutai-labs/moshi-finetune.

## Dual-stream model

The README states that one audio stream is Moshi speaking and the other is the user speaking, plus text tokens for Moshi's own speech. A small depth transformer models codebook dependencies inside a frame. A 7B-parameter temporal transformer models time. The paper names the text backbone Helium and specifies the depth transformer as 6 layers, dimension 1,024, 16 heads.

Released voices are synthetic: Moshiko and Moshika, plus the Mimi codec. The model card says the system is trained to produce one voice to avoid impersonation.

## Scheduling

Mimi emits a frame every 80 ms. The trained dialogue model uses an acoustic delay of one frame in its post-training and fine-tuning stages. Theoretical latency in the README is 160 ms. Reported practical latency is as low as 200 ms on an L4. This machine has not run the model.

The MLX and Rust servers use a fixed cache and, per the FAQ, stop after about five minutes. That matters for the thirty-minute stability test: those runtimes, as documented, do not complete it.

## Language

The FAQ says Moshi speaks English and should not be expected to work fully in another language. Some incidental translation of words is mentioned there and is not Hindi or Hinglish support.

Helium's tokenizer is a 32,000-piece SentencePiece unigram model aimed at English. The released file is `tokenizer_spm_32k_3.model`, 552,778 bytes, LFS oid `78d4336533ddc26f9acf7250d7fb83492152196c6ea4212c841df76933f18d2d`.

## Checkpoints and sizes

Metadata from the Hugging Face tree API. Bytes are the listed file sizes.

| Repo | Weight file | Bytes |
| --- | --- | --- |
| `kyutai/moshiko-pytorch-bf16` | `model.safetensors` | 15,375,500,136 |
| `kyutai/moshiko-pytorch-q8` | `model.q8.safetensors` | 8,008,688,864 |
| `kyutai/moshiko-mlx-bf16` | `model.safetensors` | 15,375,500,136 |
| `kyutai/moshiko-mlx-q8` | `model.q8.safetensors` | 8,168,805,411 |
| `kyutai/moshiko-mlx-q4` | `model.q4.safetensors` | 4,805,545,317 |

Each dialogue repo also carries `tokenizer-e351c8d8-checkpoint125.safetensors` at 384,644,900 bytes. The standalone `kyutai/mimi` file is a different blob: 384,649,828 bytes, LFS oid `bac7e85083dcded655d24eaadde7e6eea34c0da1b35fa2d284e641bd2b942a5e`.

The README says PyTorch quantization is not supported and that a GPU with 24 GB is required. The same README lists experimental PyTorch int8 repositories. The FAQ repeats that PyTorch quantization is unavailable and that the Rust backend can run int8 on CUDA. Both statements are documented; this phase did not test either path.

The FAQ says quantizing past 4 bits caused a sharp quality drop, and that Moshi cannot currently run on an M1 or on an 8 GB GPU. A 12 GB GPU is described as possible by following GitHub issue 54. Those issue steps were not copied here and were not run.

## Training and fine-tuning

Pre-training audio in the model card is about 7 million hours, mostly English, transcribed with Whisper large-v3. Duplex behaviour is attributed to Fisher (about 2,000 hours, originally 8 kHz, upsampled) plus later supervised and synthetic conversation data. The pre-training set will not be released, per the FAQ. Training compute on the model card is 1,016 H100 GPUs.

`moshi-finetune` supports LoRA and full fine-tuning through a YAML config. Recommended LoRA settings in the README are rank 128, scaling 2, `duration_sec` 100, `batch_size` 16. Reported peak allocated memory is 39.6 GB for 1×H100 and 23.7 GB for the 8×H100 run. The README does not say whether the 8-GPU figure is per device. Dependencies include Python >= 3.10 and `torch==2.6`. Data is stereo WAV, a JSONL duration index, and a JSON transcript per file. The left channel is Moshi and the second channel is the user. LoRA export is `lora.safetensors` plus `config.json`, loaded by `moshi.server --lora-weight`. Full fine-tunes export `consolidated.safetensors`.

That procedure changes the teacher. It does not shrink it to 200 MB.

## Licence

Python code under `moshi/LICENSE` is MIT. Rust code under `rust/LICENSE` is Apache-2.0. The README assigns MIT to the web client as well. Weights are CC-BY-4.0. `moshi-finetune` is Apache-2.0 and credits `mistral-finetune`, also Apache-2.0.

## Apple Silicon

An MLX path exists. The official FAQ still says an M1 is not a supported Moshi host. This Mac is an M1 with 8 GB, and its default Python is an x86_64 Rosetta build, which is the wrong kind of interpreter for MLX even before memory is considered.
