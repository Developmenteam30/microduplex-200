# MD-003B1 external data

This is a licensed external corpus. It is not participant audio and it has no consent ids. The project hold is unchanged. Codec training has not started.

## What was downloaded

Repository: `google/fleurs`
Revision: `70bb2e84b976b7e960aa89f1c648e09c59f894dd`
Source: https://huggingface.co/datasets/google/fleurs

Only the training parquet files were fetched:

| Config | Language | Rows | Source bytes | SHA-256 |
| --- | --- | --- | --- | --- |
| hi_in | Hindi | 2120 | 1529543468 | `3b24169cda6ce63908f96427e4fd22481bfa9b2ff9ad112b129908f927e2531b` |
| en_us | English | 2602 | 1721501976 | `0472c0b6eb31427c50350e8d44d5151ec9febfe26ffceaa6806c894806e87c07` |

Those checksums match the Hugging Face LFS ids for `parquet-data/hi_in/train-00000-of-00001.parquet` and `parquet-data/en_us/train-00000-of-00001.parquet`. Validation and test files were not downloaded.

LibriSpeech `train-clean-100` was not downloaded. Common Voice, Human-1, Moshi, Kathbath, and Shrutilipi were not downloaded.

## Audio

Each row stores an IEEE float WAV at 16000 Hz. Those bytes were written unchanged under `datasets/external/fleurs/hi_in/original/` and `datasets/external/fleurs/en_us/original/`.

A separate copy was written at 24000 Hz, mono, 16-bit PCM under `datasets/processed/fleurs/`. The conversion is `audioop.ratecv`. Changing the sample rate does not improve the source.

Measured duration of the extracted files:

| Config | All rows | Passed the audio checks | Failed |
| --- | --- | --- | --- |
| hi_in | 23960.552 s | 1835 rows, 20608.244 s | 285 |
| en_us | 26966.792 s | 2250 rows, 23255.866 s | 352 |

Hindi failures: silence 201, noise 84. English failures: silence 351, clipping 1. The checks are the existing integrity, clipping, silence, duration, and noise gates. Failed rows stay on disk and are marked unusable in the manifest.

## Speakers

The published fields are id, num_samples, path, audio, transcription, raw_transcription, gender, lang_id, language, and lang_group_id. There is no speaker id. Gender was not used as an identity, and no speaker was inferred from the waveform. The speaker count is therefore unknown. Every row stays in the train split. Validation and test are empty, so no speaker was placed in two splits. A speaker-independent held-out split was not built.

## Manifest

`datasets/external/fleurs/manifest.jsonl` has 4722 rows. Each converted row records the dataset, revision, source URL, licence, attribution, container checksum, original checksum, converted checksum, both sample rates, language, original split, empty speaker pseudonym, and the processing line.

Per-file checksums live in that manifest. The two container checksums are also in `reports/md003b1_download_report.json`.
