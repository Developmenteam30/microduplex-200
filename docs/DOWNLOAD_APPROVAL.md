# Download approval report

No item below is approved. Each row is a request that still needs a decision. MD-001 did not fetch any of these files.

Disk free when the environment report was generated: 37,616,553,984 bytes. RAM: 8,589,934,592 bytes. A file that fits on disk can still be impossible to run.

| Model | Source | Listed size | Licence | Why it would be downloaded | Decision |
| --- | --- | --- | --- | --- | --- |
| Moshiko PyTorch bf16 | https://huggingface.co/kyutai/moshiko-pytorch-bf16 | `model.safetensors` 15,375,500,136 bytes plus bundled Mimi 384,644,900 bytes | CC-BY-4.0 weights | Official PyTorch teacher for English duplex and for moshi-finetune. README asks for about 24 GB of GPU. | Wait |
| Moshiko MLX int4 | https://huggingface.co/kyutai/moshiko-mlx-q4 | `model.q4.safetensors` 4,805,545,317 bytes plus bundled Mimi 384,644,900 bytes | CC-BY-4.0 | Smallest published Moshi language-model file. FAQ says M1 and 8 GB GPU are not supported, so this Mac is the wrong host. | Wait |
| Moshiko MLX int8 | https://huggingface.co/kyutai/moshiko-mlx-q8 | `model.q8.safetensors` 8,168,805,411 bytes plus Mimi | CC-BY-4.0 | Larger than int4 and still not a 200 MB student. | Wait |
| Moshiko PyTorch int8 | https://huggingface.co/kyutai/moshiko-pytorch-q8 | `model.q8.safetensors` 8,008,688,864 bytes plus Mimi | CC-BY-4.0 | README calls PyTorch int8 experimental. FAQ says PyTorch quantisation is not supported. | Wait |
| Mimi hub file | https://huggingface.co/kyutai/mimi | `model.safetensors` 384,649,828 bytes | CC-BY-4.0 | Standalone codec. Different blob from the dialogue bundle. Already over the 200 MB package limit. | Wait |
| Human-1 | https://huggingface.co/VoiceArena/Human-1 (API alias `JoshTalksAI/Human-1`) | `model.safetensors` 30,750,958,336 bytes, Mimi 384,644,900 bytes, Hindi tokenizer 1,080,022 bytes | CC-BY-4.0 | Hindi teacher. Does not fit in 8 GB RAM. `joshtalks/Human-1` returned HTTP 401 and is not the URL to fetch. | Wait |
| DailyTalkContiguous | https://huggingface.co/datasets/kyutai/DailyTalkContiguous | moshi-finetune README says 14 GB | Not opened | Example fine-tuning audio. Not required to design the student contract. Would be an external audio download. | Wait |

Source clones of the Git repositories, without LFS weights, are also not approved in this phase. The research notes were written from public pages and file metadata.

If one download is approved later, approve a single row, a destination directory outside the Qwen cache, and a machine that can actually load it. Do not approve the set.
