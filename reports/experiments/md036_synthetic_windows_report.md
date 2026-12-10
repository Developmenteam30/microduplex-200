# MD-036 synthetic Windows report

Date: 2026-12-10. Starting commit: `b739698140d09e49e38753dcd4796a666627f2a3`. Experiment commit: `c1eca65c1785f4b0802bb360cb314e787f55f211`.

The 200-step run completed. It is a pipeline and CPU test on tones and silence. It is not a speech result.

## Environment

| Item | Value |
| --- | --- |
| Python | 3.12.10 |
| PyTorch | 2.11.0+cpu |
| OS | Windows-11-10.0.26200-SP0 |
| CPU | AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD |
| Device | cpu |
| CUDA available | false |
| Threads | 4 |
| Elapsed time | 42.383 seconds |
| Optimizer-step time | 36.896 seconds |
| Mean step time | 0.184 seconds |
| Peak RSS | 494,419,968 bytes |

Elapsed time includes validation at steps 0, 50, 100, 150, and 200. The 36.896 seconds are the optimizer steps only.

## Data and model

| Item | Value |
| --- | --- |
| Dataset SHA-256 | `f0ffe0e4ffd478fc0aa1b709e2e19f858430141fe0d508c3f4b516275977f216` |
| Dataset fingerprint | `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af` |
| Source | canonical, 8 train and 4 validation |
| Configuration fingerprint | `f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220` |
| Architecture | Candidate C, `c_compact`, 3,982,720 parameters |
| Context | 150 frames |
| Seed | 20261208 |
| Initialization seed | 20261203 |
| Batch size | 1 |
| Learning rate | 0.0001 |
| Weight decay | 0.01 |
| Gradient clip | 1.0 |
| Initial fingerprint | `15e4851c2817d80bd9c441ab004035b640ad0beb4bc6fd481de09aae4ad0658e` |
| Trained fingerprint | `2cf78ce745084a9043a3dfb658135d5a433ca1622bd9717d64ab3d2172aedc6d` |
| Max absolute weight change | 0.033061783760786057 |

The baseline copy’s fingerprint was still `15e4851c…` after the run. No optimizer parameter referred to that copy.

## Metrics

| Step | Train loss | Train token accuracy | Validation loss | Validation token accuracy |
| --- | --- | --- | --- | --- |
| 0 | 7.4822304248809814 | 0.0 | 7.482364296913147 | 0.0010416666666666667 |
| 50 | 7.453734755516052 | 0.012291666666666666 | 7.461671948432922 | 0.0010416666666666667 |
| 100 | 7.406686007976532 | 0.16260416666666666 | 7.427359580993652 | 0.10625000000000001 |
| 150 | 7.335039258003235 | 0.3127083333333333 | 7.374753475189209 | 0.22291666666666668 |
| 200 | 7.241843342781067 | 0.33 | 7.309456706047058 | 0.22041666666666668 |

Final training terms: codes 6.726710379123688, user activity 0.6547780409455299, companion activity 0.6301584169268608, turn 1.2907284498214722. Backchannel, distill, interruption, and overlap stayed 0.0. Those terms are properties of this synthetic loss, not evidence of those conversational behaviors.

## Checkpoint

| Item | Value |
| --- | --- |
| Path | `experiments/md036_candidate_c_synthetic_windows_001/checkpoint.pt` |
| Bytes | 63,820,960 |
| SHA-256 | `1862c39875f7bddc1c41ae9a31b72b847ff2ad904e3e3f7c8c60ae362b55849a` |
| Reload logit max abs | 0.0 |

The file is larger than the MD-028 checkpoint because it also stores the optimizer state and the initial weights used for resume. It is gitignored.

## Frozen assets after the run

d1, the streaming adapter, the YAML blob, the EnCodec checkpoint, and the Candidate C fingerprint were all unchanged. `source_errors` were null. The real-data gate was `DENY` and `training_authorized` was false.

## Comparison with MD-028

MD-028 reported train loss 7.482230365276337 to 7.242163360118866, validation loss 7.48236 to 7.309709787368774, train token accuracy 0 to 0.3314583333333333, and validation token accuracy 0.0010416666666666667 to 0.22104166666666664, in about 50.669 seconds of training on an M1 with 4 threads.

The losses moved in the same direction and landed close to those figures. They are not the same weights. MD-028’s baseline fingerprint was `91de50bc32501a930bc60c7b5c8a644005c906d23e58724c363cbbc5c2fd5cd9`. This Windows torch 2.11 initialization fingerprint is `15e4851c…`. The dataset fingerprint matches because the run loaded the canonical artifact instead of encoding tones again.

Other differences: this elapsed time includes five validation passes; the RSS stop is 3 GB rather than MD-028’s 400 MB growth stop; peak RSS was 494,419,968 bytes and the stop did not fire.

## Limits

Do not read these numbers as Hindi, English, Hinglish, speech, or full-duplex ability. IndicVoices, NOTSOFAR-1, AMI, and Switchboard remain blocked. No dataset was downloaded.

## Tests

`python -m unittest tests.unit.test_md036_research` was run after the training script’s progress line was added. 8 tests, 8 passed, 0 failed, 2.566s. Those tests do not take optimizer steps.

## Reproduce

`.venv-windows-cpu\Scripts\python.exe scripts\md036_synthetic_baseline.py`

The command refuses to start if `checkpoint.pt` or `latest.pt` already exists. `--resume` continues from `latest.pt`.
