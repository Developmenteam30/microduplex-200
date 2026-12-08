# MD-003C2 results

C3-D is not successful. The codec is not frozen. The original checkpoint is unchanged: `cb18c98739d666cb61f0078800b5932740b65e87a67b084939f0bbd4d65fd497`. The C3-D checkpoint is `checkpoints/md003c2/c3d/best.pt`, SHA-256 `47fd9a5cc4a650a1f3ed66c694c59fcdb76922a0343e47f96b6f78762a70750a`, selected step 500, seed 20261202.

The smoke test replaced 64 dead rows, kept a finite loss and finite gradients, reloaded the checkpoint, and left the original hash in place. Peak RSS for the 500-step run was 1,549,717,504 bytes. The test split was not used.

## Validation, same windows for both

| | Hindi STOI | Hindi ESTOI | Hindi SNR | English STOI | English ESTOI | English SNR | Correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C3 | 0.071 | 0.008 | −0.94 dB | 0.150 | 0.032 | −1.74 dB | about 0 |
| C3-D | 0.186 | −0.005 | −47.66 dB | 0.264 | −0.002 | −45.57 dB | 0.021 / 0.000 |

Waveform L1 went from 0.026 and 0.033 to 5.52 and 5.57. Log-spectral distance improved (5.65 to 3.44 Hindi, 6.25 to 4.05 English). The reconstruction loss and spectral-convergence term did not: Hindi spectral convergence on active frames was 2064 and English was 4900. Training loss stayed finite. The largest step reached spectral convergence 812, and the largest selection score was 20,421. Neither is the earlier 6.3×10^7 silence explosion. Silent-frame counts on the training clips were 0. The large values are a loud reconstruction, not a division by a silent norm.

## Codebooks

On the validation assignment the baseline uses 1, 3, 4, and 4 entries, with perplexity 1.00, 1.83, 1.99, and 1.60. C3-D uses 5, 8, 10, and 8 entries, with perplexity 2.48, 4.83, 3.83, and 3.39. Dead-code fraction stays above 0.99 for every book. One code still takes the majority of frames in each book.

During training the 50-step windows did move. The second window reached 47, 32, 28, and 33 active entries, and later windows reached perplexity above 30. Those rows were not used on the next window, so they were replaced again. The run replaced 8000 rows and did not leave a used codebook. More steps would repeat that replacement.

## Package, latency, listening

The C3-D INT8 file is 50,062,454 bytes. The paired baseline export is 50,064,854 bytes. Both are under the 200 MB package limit and the C3 cap was not changed.

Desktop encode and decode of 1.28 s took 0.34 s and 0.65 s for C3-D. Offline and streaming outputs differ by a maximum absolute sample value of 8.72, against 0.00057 for the original C3. These are desktop CPU numbers. They are not a full-duplex or mobile result.

Blinded pairs are listed in `reports/md003c2_listening_manifest.csv`. The score sheet is empty. Listening is pending.

## Why the codebook closed again

The quantizer has no EMA. Gradient updates touch only the rows that win the nearest-neighbor assignment, and a step has four frames. Replacing 200 unused rows with stored residuals does not make those rows the nearest code for later frames. The next window counts them as inactive and replaces them. A row that does win carries an encoder-scale vector into a decoder that was trained on near-zero codes, which is the waveform-level regression.

The next change is to make a revived row the winner for the frame it came from and to keep it for longer than one unused window, at the scale of the rows the decoder already uses. Adding steps to this loop will not fill the books.

## Records

- `docs/MD003C2_CODEBOOK_RECOVERY.md`
- `docs/MD003C2_SPECTRAL_STABILITY.md`
- `scripts/train_c3d.py`
- `microduplex/codec/codebook_recovery.py`
- `microduplex/codec/objectives.py`
- `reports/md003c2/c3d_train.jsonl`
- `reports/md003c2_baseline.json`
- `reports/md003c2_c3d.json`
- `reports/md003c2_codebook_usage.json`
- `reports/md003c2_listening_manifest.csv`
