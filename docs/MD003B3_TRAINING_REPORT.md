# MD-003B3 training report

C1, C2, and C3 were trained separately on the accepted FLEURS train split. No codec was frozen. No listening result was recorded. The participant-consent status stayed PROJECT_HOLD.

## Data and policy

Revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. The precheck kept 4085 train, 312 validation, and 551 test rows. Rejected rows stayed out. Training files do not point at validation or test. Licence and attribution records were present.

Each candidate used seed 20261202, Adam at 1e-4, batch size 1, 500 steps, and 4 frames (7680 samples, 0.32 s). Hindi and English alternated. Checkpoints were chosen by the unweighted mean of the Hindi and English validation losses on 8 clips per language. The full accepted validation set was scored after that choice. The test set was scored once and was not used to pick a checkpoint.

Metrics below use the first 7680 samples of each accepted clip. They are objective measurements, not a listening test.

## Validation

| | Hindi loss | Hindi SNR dB | Hindi spectral distance | English loss | English SNR dB | English spectral distance |
| --- | --- | --- | --- | --- | --- | --- |
| C1 | 3.170 | -31.85 | 3.622 | 3.858 | -29.68 | 4.640 |
| C2 | 3.182 | -35.49 | 3.605 | 3.858 | -33.17 | 4.603 |
| C3 | 3.126 | -18.92 | 3.590 | 3.809 | -16.56 | 4.604 |

Envelope correlation, which is not STOI, was -0.208 Hindi and -0.304 English for C1, 0.212 Hindi and 0.605 English for C2, and -0.051 Hindi and 0.020 English for C3. English reconstruction loss stayed higher than Hindi for every candidate.

## Test, not used for selection

| | Hindi loss | Hindi SNR dB | English loss | English SNR dB |
| --- | --- | --- | --- | --- |
| C1 | 2.977 | -31.75 | 3.809 | -28.29 |
| C2 | 2.988 | -35.37 | 3.809 | -31.79 |
| C3 | 2.933 | -18.94 | 3.761 | -15.19 |

PESQ was not applied. Its reference input is 8 kHz or 16 kHz, and these reconstructions are 24 kHz. STOI was not measured.

## Size and desktop timing

| | Encoder params | Decoder params | INT8 file bytes | Encode samples/s | Decode samples/s | Peak RSS bytes |
| --- | --- | --- | --- | --- | --- | --- |
| C1 | 14689068 | 14688941 | 29966290 | 100695 | 63602 | 1178628096 |
| C2 | 19627562 | 19627435 | 39844050 | 79852 | 54206 | 1412157440 |
| C3 | 24737022 | 24736895 | 50061842 | 62778 | 41090 | 1539522560 |

The quantizer has 524288 parameters in each candidate. Caps were not changed. The frame hop is 0.08 s. Encode, decode, and streaming times were measured on this desktop CPU. They are not Android or iOS figures. The encoder remained causal. The streaming decode did not match the offline decode within the existing 1e-4 check, so streaming is not claimed.

## Listening material

Matched source and reconstruction clips from validation are under `reports/md003b3/listening/`. No person has scored intelligibility, pronunciation, naturalness, or artefacts. `human_listening_passed` is false for all three. The codec gates did not pass.

## What was not done

No dialogue transformer was trained. Hinglish was not evaluated. Full-duplex behaviour was not evaluated. No shipping codec was selected.
