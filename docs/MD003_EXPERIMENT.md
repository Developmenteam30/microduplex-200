# MD-003 codec experiment

Status: approved, codec only. The dialogue transformer is not being trained. Moshi and Human-1 are not being fine-tuned.

The question is whether a new causal codec at 24 kHz and 12.5 Hz can reconstruct speech inside the size caps. A lower training loss is not enough to freeze it.

## Configurations

These are experiments. They are not approved shipping sizes. The complete student, still at the MD-002 budgets for the transformer, embeddings, heads, language conditioning, quantizer ceiling, and reserve, stays under 200,000,000 int8 bytes in every row.

| Id | Encoder cap | Decoder cap | Fitted encoder | Fitted decoder | Complete int8 ceiling |
| --- | --- | --- | --- | --- | --- |
| C1 | 15,000,000 | 15,000,000 | 14,689,068 | 14,688,941 | 107,000,000 |
| C2 | 20,000,000 | 20,000,000 | 19,627,562 | 19,627,435 | 117,000,000 |
| C3 | 25,000,000 | 25,000,000 | 24,737,022 | 24,736,895 | 127,000,000 |

The fitted counts were checked against the PyTorch modules. Quantizer tables are 524,288 parameters (4 × 1,024 × 128), under the 2,000,000 ceiling. Hop is 1,920 samples. Codes for two frames are shaped `[batch, 4, 2]`.

## Gates

`microduplex/codec/gates.py` fails a run unless all of the following are true:

- 24 kHz, 12.5 Hz, causal encoder, streaming decoder.
- Encoder and decoder parameter counts at or under that run's cap.
- Hindi, English, and Hinglish were actually evaluated.
- A human listening test passed, and speech content was preserved.
- The exported checkpoint size is a measured file size.
- Inference did not use the network.

`training_loss_decreased` cannot satisfy the listening gate.

## What has been run

`reports/md003_c1_smoke.json` is a two-step C1 run on synthetic noise. Encoder and decoder counts matched the table. The encoder ignored a change in the last samples when reading earlier frames. Streamed decoding matched the offline decoder. Two frames, 160 ms of audio, took 0.276 seconds on the x86_64 process. Peak resident memory was 1,023,848,448 bytes. Neither figure is a phone result. The int8 export of that run is 29,967,266 bytes. The reconstruction loss fell from 10.09 to 9.34, and the gate rejected the run.

No consented Hindi, English, or Hinglish corpus is in the repository. None was downloaded. Phoneme, prosody, speaker-similarity, intelligibility, and phone measurements are therefore not measured.

## What a passing run still requires

1. A consented corpus with the three language labels, on a machine that can train.
2. Reconstruction listening by people, using `docs/MD003_LISTENING_PROTOCOL.md`.
3. A measured export of the trained checkpoint.
4. A separate mobile timing run. Timing on this Mac is not a mid-range phone result.

The local virtualenv is CPython 3.12.13 x86_64, created because the installer itself was running under Rosetta, with torch 2.2.2. That stack can check the graph. It is the wrong interpreter for a long native training run.
