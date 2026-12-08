# Project specification

MicroDuplex-200 is a research effort to distill useful full-duplex behaviour from existing open-weight teachers into a new student. The student is not designed in this phase.

## Hard requirements

- All neural weights and required neural assets together must stay strictly below 200 MB, defined here as 200,000,000 bytes.
- Hindi, English, and Hinglish.
- Simultaneous audio input and audio output.
- Interruptions, overlapping speech, and backchannels.
- Continuous streaming audio.
- Fully offline inference.
- A later Android and iOS deployment on mid-range phones.

Sequential speech recognition followed by speech synthesis does not satisfy the duplex requirement. The evaluation gate in `evaluation/duplex/scenarios.py` rejects that pipeline.

## Out of scope

Companion personality, memory, authentication, payments, subscriptions, and the consumer application are out of scope. Training and weight downloads are out of scope for MD-001.

## Teachers under study

- Moshi: https://github.com/kyutai-labs/moshi and https://arxiv.org/abs/2410.00037
- Human-1: https://huggingface.co/VoiceArena/Human-1 and https://ai.joshtalks.com/research/human-1
- Fine-tuning reference: https://github.com/kyutai-labs/moshi-finetune

The URL `https://huggingface.co/joshtalks/Human-1` returned HTTP 401 during this inspection. The public model card and file hashes used here are from `VoiceArena/Human-1`, which is the repository id returned for `JoshTalksAI/Human-1`.

## Phase rule

A fine-tuned Moshi checkpoint remains a large Moshi checkpoint. LoRA does not create the 200 MB student.
