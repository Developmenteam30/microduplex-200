# Decisions

## 2026-12-02

1. MD-001 does not download teacher weights and does not train.
2. The package limit is 200,000,000 bytes, decimal. It is a target, not a result.
3. The bundled Mimi file of 384,644,900 bytes is over that limit by itself. A plan that embeds the published file unchanged is rejected.
4. Moshi and Human-1 share that Mimi blob and do not share text tokenizers. Distillation code must not treat the tokenizers as interchangeable.
5. Channel order is unresolved between the two teachers. Manifests in this repo name `speaker_a_channel` and `speaker_b_channel` instead of assuming left means the model.
6. Sequential ASR plus TTS cannot be marked full-duplex. The check is in code.
7. This Mac is an M1 with 8 GB. The official Moshi FAQ says that class of machine cannot run Moshi. Human-1's fp32 file is 30.75 GB. Local teacher inference is out of scope.
8. The default Python is 3.14.7 x86_64 under Rosetta. It was not replaced. A later MLX or Moshi environment needs a separate native arm64 virtualenv, and only after a download is approved.
9. Existing Qwen cache files and any llama.cpp install outside `PATH` were not modified. llama.cpp was not on `PATH`.
10. No runtime is chosen. Android and iOS options stay in `docs/RUNTIME_RESEARCH.md`.
11. MD-002 was proposed as a student-contract experiment. The 2026-12-02 continuation below is that decision. It still does not start training.

## 2026-12-02 — MD-002

12. The bundled Mimi checkpoint stays ineligible. So do the inspected NanoCodec and FocalCodec-Stream files, because those published files are also over 200,000,000 bytes.
13. The student will not reuse Mimi token ids. Teacher supervision is waveform, timing, and retokenized text.
14. The architecture to test next is an iterative co-design: causal 24 kHz / 12.5 Hz codec, then a dual-stream transformer on that codec's codes.
15. The int8 design cap is 87,000,000 parameters plus a 20,000,000 byte reserve, 107,000,000 theoretical bytes. fp16 of that cap is not an accepted shipment plan.
16. Student data uses channel 0 as the user and channel 1 as the companion.
17. MD-003 was named and is now approved as codec-only work. The 87M int8 cap stays provisional. C2 and C3 may be tested. The complete model still has to stay under 200 MB.

## 2026-12-02 — MD-003

18. Train and evaluate only the codec. Do not fine-tune Moshi or Human-1. Do not train the dialogue transformer.
19. C1, C2, and C3 are experimental codec sizes. A falling loss does not freeze a codec. Human listening in Hindi, English, and Hinglish is required.
20. Channel 0 remains the user and channel 1 remains the companion. Mimi token ids stay rejected.
