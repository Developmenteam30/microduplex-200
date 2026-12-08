# MD-002 decision record

Date: 2026-12-02. Decision only. No training, download, or GPU rental follows from this file.

## Decision

The next architecture to test is an iterative co-design:

1. A new causal codec at 24 kHz and 12.5 Hz, with a 15M encoder cap, a 15M decoder cap, and at most 2M quantizer parameters.
2. A dual-stream transformer that consumes user codes and emits companion codes on that same grid, inside the remaining int8 cap.
3. Teacher supervision by waveforms, timing, and retokenized text. Not by Mimi token ids.

The shipped precision assumed by the cap is int8. The theoretical total is 107,000,000 bytes, including a 20,000,000 byte reserve. The checker is `research/architecture/budget.py`.

## Evidence used

- Mimi's bundled file is 384,644,900 bytes and cannot be reused unchanged.
- EnCodec 24 kHz is a measured 23,273,218 parameter causal codec and a 93,119,608 byte file, at 75 Hz rather than 12.5 Hz.
- NanoCodec's card states a non-causal encoder, and the published `.nemo` file is 423,311,360 bytes.
- FocalCodec-Stream's causal checkpoint is about 996 MB and 249M parameters, at 50 Hz, trained on English Libri speech.
- SNAC 24 kHz is 19.8M parameters and a 79,488,254 byte file, without a causal-encoder claim in its README.
- Moshi and Human-1 share Mimi ids with each other and will not share them with a new quantizer.

## Rejected

- Shipping Mimi, including an unmeasured int8 copy, as the student codec.
- Shipping NanoCodec, FocalCodec-Stream, EnCodec, or SNAC as the student codec.
- Joint codec and LM training as the first experiment.
- Any sequential ASR, LLM, and TTS design.
- Treating the 107 MB figure as a measured model.

## Unresolved risks

- A 30M-parameter causal codec may be too small for 12.5 Hz speech. The public low-frame-rate codecs are larger, or not causal.
- Four codebooks may be too few. Eight were the teacher setting.
- Hindi, English, and Hinglish are all unmeasured. Hinglish has no teacher.
- Int8 quality is unmeasured. fp16 of this parameter cap is not an acceptable shipment plan.
- Phone RAM for the cache is unmeasured.
- CC-BY obligations if Mimi features are later used as a teacher are still not a legal clearance.
- NVIDIA's licence was not fully read and that model was not selected.

## Next experiment, not started

Name: MD-003 — causal codec reconstruction at the MD-002 cap.

Scope if later approved: train only the codec, on a rented GPU, and evaluate Hindi, English, and Hinglish reconstruction and streaming causality. Do not train the dialogue model in that experiment. Do not download Moshi or Human-1 unless a separate approval names the file.

This record does not approve MD-003.
