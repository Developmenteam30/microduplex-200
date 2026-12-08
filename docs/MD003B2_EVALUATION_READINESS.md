# MD-003B2 evaluation readiness

Training did not start. The participant-consent status remains PROJECT_HOLD. The external gate does not open that hold.

## Official splits

Validation and test exist in revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. They were downloaded for Hindi and English only. Training rows were not moved.

| Split | Hindi rows | Hindi accepted | English rows | English accepted |
| --- | --- | --- | --- | --- |
| train | 2120 | 1835 (20608.244 s) | 2602 | 2250 (23255.866 s) |
| validation | 239 | 204 (2198.511 s) | 394 | 108 (1224.235 s) |
| test | 418 | 380 (4364.084 s) | 647 | 171 (1990.013 s) |

Rejected validation and test rows failed the existing silence check. Sampled English failures are quiet in the original float audio, with peaks around 0.01 to 0.02, so the rejection is not a resampling artifact. The silence threshold was not changed. Rejected files stay in their official split and are excluded from metric denominators.

No source filename or original checksum appears in more than one split. The `id` column repeats inside a split and does not cross splits. The published fields do not define `id` or `gender` as a speaker identifier. Speaker independence is unknown. No speaker hash was created. A random file split was not used and would not prove speaker independence.

## Conversion

Source audio is 16000 Hz IEEE float WAV. Copies are 24000 Hz, mono, 16-bit PCM, written beside the training set under `validation/` and `test/`. Six previously accepted training files were reconverted in memory. All six checksums matched the stored files, and those files were left unchanged. `audioop.ratecv` is one sample shorter than `round(source_count * 24000 / 16000)` on those files. That difference is recorded. It was not used as a reason to replace the accepted training audio.

## Protocol

Training uses the official train split. Validation and test use the official splits of the same names. Metrics are reported for Hindi, for English, and for the two combined. They are reconstruction error, spectral distortion, latency, parameter count, and package size. A loss or a synthetic clip is not speech-quality evidence. Human listening remains required before any codec freeze. This corpus has no Hinglish split, so it cannot satisfy the three-language codec gate.

Reproducibility requires this revision, the container checksums, the conversion method, and the manifest row checksums. Rejected rows stay marked unusable.

## Gates

`microduplex/external_gate.py` accepts a licensed FLEURS record only with the pinned revision, CC-BY-4.0 evidence, attribution, a separated text record, unused transcripts, audio validation, and all three official splits. It sets `opens_participant_gate` false. `project_status()` is still PROJECT_HOLD and `md003b_training` is still false.

## Sufficiency

The official Hindi and English train, validation, and test audio is present and checked. That is enough to define a controlled reconstruction experiment on these official splits. It is not a speaker-independent evaluation. The English rows that pass the current silence gate are 1224.235 validation seconds and 1990.013 test seconds.
