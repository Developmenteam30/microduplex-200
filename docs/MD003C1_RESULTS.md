# MD-003C1 results

No experiment is recommended. C3 is not frozen. The original checkpoint hash is unchanged: `cb18c98739d666cb61f0078800b5932740b65e87a67b084939f0bbd4d65fd497`.

The smoke test of C3-C used two steps and peaked at 1,307,865,088 bytes. Training continued. Test audio was not used. No teacher was loaded. Human listening files were written and not scored.

## Validation

The baseline numbers are the MD-003B4 scores of the original checkpoint. The experiment numbers are from the selected checkpoint of each 400-step run. STOI and ESTOI use pystoi 0.4.1 on clips with at least 24,960 samples. SNR is unscaled.

| Run | Hindi STOI | Hindi ESTOI | Hindi SNR | English STOI | English ESTOI | English SNR | Selected step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C3 baseline | 0.071 | 0.008 | −0.94 dB | 0.150 | 0.032 | −1.74 dB | 400, original |
| C3-A | 0.101 | 0.004 | −4.35 dB | 0.158 | −0.001 | −4.27 dB | 400 |
| C3-B | 0.057 | 0.010 | −2.55 dB | 0.082 | 0.021 | −3.05 dB | 300 |
| C3-C | 0.032 | 0.010 | −0.69 dB | 0.075 | 0.028 | −1.44 dB | 200 |

C3-A raises Hindi STOI by 0.029 and English STOI by 0.008. ESTOI falls for both languages, and SNR falls by about 3 dB. The codebook still uses 3, 5, 9, and 5 entries. That is not an intelligibility improvement.

C3-B lowers Hindi STOI to 0.057 and English STOI to 0.082. Codebook 0 returns to perplexity 1.0.

C3-C lowers Hindi STOI to 0.032 and English STOI to 0.075. SNR stays near the baseline. The codebooks use 2 or 3 entries each.

## Why the spectral runs did not help

The multi-resolution objective adds spectral convergence as `||S − Ŝ|| / max(||S||, 1e-5)`. On quiet openings that denominator is tiny, so the validation score for Hindi reached 6.3×10^7 on C3-C and 6.6×10^5 on C3-B. C3-C training losses spiked above 100 on 44 Hindi steps and 52 English steps. The median step loss was 9.6 for Hindi and 12.2 for English, so neither language was dropped. The spikes are the spectral term, and they did not create new codes.

## Package, memory, streaming

Each exported INT8 file is 50,062,454 bytes. The C3 ceiling remains 127 MB and the package limit remains 200 MB. Caps were not changed.

Desktop peak RSS was 1.38 GB for C3-A, 1.52 GB for C3-B, and 1.56 GB for C3-C. On one 1.28 s clip, encode took 0.41–0.48 s and decode took 0.63–0.67 s. Offline and streaming outputs differ by at most 0.014 in absolute sample value. These are desktop CPU measurements. They are not a full-duplex or mobile result.

## Listening

Reconstruction wavs are under `reports/md003c1/listening/`. No listening scores were collected, so listening does not support a choice.

## Next correction

The collapsed codebook is unchanged: dead-code fraction stays above 0.99 and perplexity stays below 6. Another spectral weight will not add the missing codes. The next experiment should keep the encoder and decoder, reset or replace unused codebook rows on a new copy, and use a spectral term whose denominator cannot collapse on quiet audio. That change needs its own run. It is not a reason to alter the C3 caps or to freeze this checkpoint.

## Reproducible records

- Diagnosis: `scripts/diagnose_c3.py`, `reports/md003c1_diagnosis.json`
- Training: `scripts/train_c3_intelligibility.py`, seed 20261202
- Objectives: `microduplex/codec/objectives.py`
- Isolation check: `microduplex/c3_guard.py`
- Logs: `reports/md003c1/c3a_train.jsonl`, `c3b_train.jsonl`, `c3c_train.jsonl`
- Checkpoints: `checkpoints/md003c1/c3a/best.pt` SHA-256 `4132eb0a9d02aa95a2b961eb1eff27fbfc463d364b58ec0fa3a9d312d4a42141`; `c3b/best.pt` `29db647044be13a48d1c9d7326abd0c52b3dba8015b8f38839a1ae7a150cea44`; `c3c/best.pt` `45aa0b45436cafd7f09823b921a49d80dca1c3a43ff949c3d72680adeb19aed1`
- Reports: `reports/md003c1_baseline.json`, `md003c1_experiment_a.json`, `md003c1_experiment_b.json`, `md003c1_experiment_c.json`
