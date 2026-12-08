# Experiment plan

## MD-001 — Teacher architecture and feasibility assessment

Status: implemented as a research environment. No weights downloaded. No training started.

| Task | Outcome |
| --- | --- |
| Inspect local hardware | `scripts/inspect_environment.py`, `reports/environment.json`, `docs/HARDWARE_ASSESSMENT.md` |
| Initialise the repository | `AI-Practice/microduplex-200/` |
| Study Moshi, Human-1, and moshi-finetune | Docs in `docs/`. Repositories were read remotely. They were not cloned and their weight files were not fetched. |
| Record architecture differences | `docs/ARCHITECTURE.md`, `docs/MODEL_COMPARISON.md` |
| Manifest schema and validation | `datasets/schemas/`, `microduplex/manifest.py` |
| Audio metadata | `microduplex/audio.py` using the standard-library `wave` module |
| Benchmark reports | `microduplex/reports.py`. Metrics stay `not_measured`. |
| Compression comparison | `docs/COMPRESSION_RESEARCH.md` |
| GPU boundary | This Mac is not a training or teacher-inference machine. |
| Download approval list | `docs/DOWNLOAD_APPROVAL.md` |

## What still needs a GPU

- Loading Moshi bf16. The README's own guidance is a GPU with about 24 GB.
- Loading Human-1 fp32. The weight file is 30.75 GB, so the GPU must be larger than this Mac by a wide margin. Exact inference memory was not published in the sources used.
- Any LoRA or full fine-tune. The published LoRA example peaks at 39.6 GB on one H100.
- Any distillation or student training. The student does not exist, so a GPU count would be invented.
- Real duplex scores for tests A–F.

A GPU is not required to keep designing the manifest format, the package budget, or the student I/O contract.

## MD-002 — codec and student architecture decision

Status: decided in writing. No weights downloaded. No training started. No GPU rented.

| Record | Role |
| --- | --- |
| `docs/MD002_CODEC_RESEARCH.md` | Published codecs checked against streaming, size, language, and licence |
| `docs/MD002_ARCHITECTURE_OPTIONS.md` | Compress Mimi, replace Mimi, or co-design; student interface |
| `docs/MD002_PACKAGE_BUDGET.md` | Int8 design cap, 107,000,000 theoretical bytes |
| `docs/MD002_DISTILLATION_STRATEGY.md` | Waveform and timing supervision, not Mimi token ids |
| `docs/MD002_DECISION_RECORD.md` | Iterative co-design selected |
| `configs/student_budget.yaml` | Machine-checked cap |

The earlier MD-002 proposal, a contract before any download, is included in that decision. The supervision choice is waveform and timing, not shared Mimi codes. Student channel 0 is the user and channel 1 is the companion.

## MD-003 — codec-only training and evaluation

Status: approved. Codec code is in the tree. No dialogue transformer. No Moshi or Human-1 fine-tune. No speech corpus downloaded.

Three experimental sizes, C1 15M+15M, C2 20M+20M, and C3 25M+25M, are fitted under those caps. Each complete-student int8 ceiling stays under 200,000,000 bytes (107, 117, and 127 MB). They are not shipping approvals.

A two-step C1 run on synthetic noise is recorded in `reports/md003_c1_smoke.json`. The loss fell and the gate rejected the run because there was no listening test. Hindi, English, Hinglish, intelligibility, and phone timing are not measured.

The listening protocol is `docs/MD003_LISTENING_PROTOCOL.md`. The run instructions are `docs/MD003_EXPERIMENT.md`.

## After a codec actually passes

1. Freeze that codec.
2. Encode student-specific audio tokens. Do not reuse Mimi ids.
3. Train the dual-stream transformer.
4. Evaluate full duplex.
5. Only then compress and deploy.

Those steps are not started.

## MD-003A — consented speech dataset validation

Status: checks are in the tree. The repository has no speech recordings and no consent records. Usable recordings: 0. Usable minutes: 0. The 30/30/30 minute Hindi, English, and Hinglish figure is a pilot target. The dataset is not ready for MD-003B. Training was not started. C1, C2, and C3 caps were not changed. The C1 noise-run loss is not speech-quality evidence.

## MD-003A2 — consent-based corpus acquisition

Status: collection spec and blank templates are in `docs/MD003A2_CORPUS_ACQUISITION.md` and `datasets/collection/`. The consent form is an unreviewed draft. Recorded files remain 0. Usable minutes remain 0. MD-003B is not ready. Training was not started.

## MD-003A3 — consent review and acquisition readiness

Status: review tracking and the withdrawal workflow are in the tree. Consent version `md003a2-draft-1` is not approved. The checklist is not legal approval. Recruitment has not started. Recordings remain 0. MD-003B is not ready. Training was not started.

## MD-003A4 — external consent approval

Status: not submitted. The repository names no data controller and no authorised reviewer, so the draft was not sent for approval. No approval evidence exists. Recruitment stays disabled. Recordings remain 0. Training was not started.

## MD-003A5 — project hold

Status: PROJECT_HOLD. The hold is derived from missing external evidence. Recruitment, recording ingestion, dataset acceptance, and MD-003B training stay disabled. No blocker is marked complete. Training was not started.

## MD-003A6 — open dataset discovery

Status: eight public candidates were audited. None is cleared for download. No audio was fetched. The participant-consent hold is unchanged. Training was not started.

## MD-003A7 — Common Voice Hindi licence review

Status: LEGAL_CLARIFICATION_REQUIRED. Corpus 27.0 Hindi was not downloaded and is not accepted. CC0 and the download-page limits were both recorded. The download gate stays closed. Training was not started.

## MD-003B1 — FLEURS train download

Status: Hindi and English FLEURS train files were downloaded at revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd. 4085 of 4722 rows passed the audio checks. Speaker ids are not in the release, so no held-out speaker split was made. LibriSpeech was not downloaded. Training has not started.

## MD-003B2 — evaluation readiness

Status: official Hindi and English validation and test audio was added at the same revision. Speaker independence is unknown. The participant hold is unchanged. The external gate is ready and does not open training. Training was not started.

## MD-003B3 — codec training

Status: C1, C2, and C3 each trained for 500 steps on the accepted FLEURS train split. Validation chose the checkpoints. The test split was not used for that choice. No codec was frozen. Listening samples were written and have not been scored. The participant hold is unchanged.

## MD-003B4 — codec evaluation

Status: the saved checkpoints were evaluated and not changed. Objective intelligibility is poor for all three. C3's lower loss does not come with better Hindi STOI. Listening scores are pending. The recommendation is to reject all three for now. That recommendation is not a freeze. The participant hold is unchanged.
