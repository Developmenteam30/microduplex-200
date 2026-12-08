# MD-003B4 evaluation

The saved C1, C2, and C3 checkpoints were evaluated. They were not trained, overwritten, or frozen. Human listening has not been scored. The participant-consent status remains PROJECT_HOLD.

## Integrity

Each selected checkpoint is `checkpoints/md003b3/<variant>/best.pt`, seed 20261202, step 400. The training log has 500 steps. Step 400 had the lowest validation selection loss, so the step-500 file was not the selected checkpoint. Validation logs are marked selection only. The test split was not used for this evaluation or for that selection. Manifest SHA-256 values match the MD-003B3 reports. Reference and reconstruction lengths match, and the stored reconstructions are not copies of the source audio.

## Objective quality

The evaluated window is the first 1.28 seconds of each accepted validation file. STOI and ESTOI use pystoi 0.4.1, which resamples 24 kHz audio to 10 kHz. Clips shorter than its frame requirement are excluded: 194 of 204 Hindi files and 99 of 108 English files were valid. PESQ was not used. No checked PESQ implementation supports this 24 kHz codec audio.

| | Hindi SNR | Hindi STOI | Hindi ESTOI | English SNR | English STOI | English ESTOI |
| --- | --- | --- | --- | --- | --- | --- |
| C1 | -6.62 | 0.123 | 0.006 | -5.90 | 0.209 | 0.022 |
| C2 | -9.64 | 0.147 | 0.008 | -8.31 | 0.241 | 0.024 |
| C3 | -0.94 | 0.071 | 0.008 | -1.74 | 0.150 | 0.032 |

Log-spectral distance is about 5.6 to 6.3 for every candidate and language. C3 has the smallest waveform error, and C2 the largest. These scores do not show intelligible speech. ESTOI stays near zero.

## Why the earlier SNR was largely negative

The MD-003B3 figure used the first 0.32 seconds without changing gain or delay. On that window the raw SNR is about -23 to -33 dB for C1 and C2, and about -11 to -17 dB for C3. The reconstruction RMS on that short window is about 0.042 for both languages, while many references are much quieter. The least-squares scale that would best match the reference is near zero, and the SNR after that scale is about 0 dB. The reported numbers above were not scaled or shifted. A scale near zero means the reconstruction is not a louder copy of the speech. The error remains about as large as the reference even after the best single gain.

The median absolute lag is 88 to 136 samples. That delay was recorded and was not removed before scoring.

## English loss gap

English validation loss in MD-003B3 was higher for every candidate. On this longer window, English reference RMS is 0.057 against Hindi 0.042, and the quiet-reference fraction is 0.12 against 0.10. English STOI is higher than Hindi STOI for every candidate, while English spectral convergence is worse, especially for C1 and C2. Training used 2250 accepted English files and 1835 accepted Hindi files, so the loss gap is not a smaller English training set. The same network processes both languages. No phoneme aligner was run, so consonant and vowel error rates were not measured.

The evidence is the higher English spectral error and the shared network. A language-specific architectural defect is a hypothesis, not a result.

## Streaming and desktop runtime

Streaming output differs from offline output by at most 0.00038 to 0.00057 in absolute sample value. That is above the older 1e-4 match check and small relative to the waveform error against the reference. Desktop real-time factor is 2.91 for C1, 3.80 for C2, and 4.65 for C3, so none keeps up with the audio on this CPU. Measured first-frame time is 0.21 to 0.33 seconds. The algorithmic hop remains 0.08 seconds. These are desktop CPU numbers, not phone results. This is not a full-duplex test.

INT8 files are 29,966,290, 39,844,050, and 50,061,842 bytes. The quantized tensor values match the MD-003B3 exports. The file hash differs because `torch.save` is not byte-for-byte stable. Codebooks are inside the weight file. There is no separate tokenizer. Peak desktop RSS was 663 MB, 915 MB, and 986 MB. Caps were not changed.

## Listening

Six validation references, with C1, C2, and C3 reconstructions, are in `reports/md003b4/listening/audio` under randomized A, B, and C labels. The score sheet does not name the candidates. Scoring is pending. No listening score was entered.

## Recommendation

Reject all three as the current quality candidate. C3 has the lowest validation loss and the least-negative SNR, and it also has the worst Hindi STOI. None of the objective intelligibility results supports continuing a candidate because its loss is slightly lower. This recommendation is not a codec freeze. A later decision can revisit the architecture and the reconstruction behaviour after a separate review. Listening scores are still absent.
