# MD-008B native Apple Silicon

Verdict: `NATIVE_ARM64_IMPROVED_BUT_FAIL`.

Context 1200 complete-frame p50 moved from 53.85 ms to 19.56 ms, and context 600 from 49.73 ms to 18.26 ms. Both stay past the 13.333 ms hop, so the real-time factor stays above 1. A trailing fragment shorter than one hop still stays pending.

Android and iOS performance remain unverified. This run did not train a model and did not write a checkpoint. The Rosetta environment and the MD-005, MD-006, MD-007, and MD-008A reports were left in place.

## Environments

The comparison uses CPU float32 and 8 PyTorch threads in both processes. MPS was not used. A material improvement means the complete-frame p50, including encoder, dialogue step, and decoder wall time, falls by at least 10% at context 600 and at context 1200.

| | Rosetta baseline | Native ARM64 |
| --- | --- | --- |
| Python | 3.12.13 | 3.12.16 |
| machine | x86_64 | arm64 |
| proc_translated | 1 | 0 |
| executable | Mach-O 64-bit executable x86_64 | Mach-O 64-bit executable arm64 |
| torch | 2.2.2 | 2.2.2 |
| default threads | 8 | 8 |
| MKLDNN | True | False |
| MPS available | True | True |
| torch CPU library | Mach-O 64-bit dynamically linked shared library x86_64 | Mach-O 64-bit dynamically linked shared library arm64 |

Frozen hashes match the recorded checkpoint, adapter, and dialogue file: True. Historical report hashes were unchanged through this run: True. Parameter count 26114816.

## Numerical equivalence

Within one environment, two stack runtimes started from seed 20261203 must produce identical codes, and hidden states must agree within atol 1e-05 and rtol 1e-05. That held on Rosetta: True. It held on native ARM64: True.

Across the two CPUs, dialogue code mismatches were 0. Hidden values differed by at most 0.00000002. Activity max abs 0.00000001. Turn max abs 0.00000001. EnCodec streaming code mismatches 0 over frame counts [10, 10]. Dialogue and EnCodec codes were compared as integers. Hidden, activity, and turn figures use values rounded to 8 decimal places before storage. The tolerance was not widened.

## Component times

Warmup 100, measured frames 1000. The cache is filled to the named context before the warmup. Encode, step, and decode are timed on the steady hop. Temporal and depth are the stack step's own clocks. Complete wall is encode plus the dialogue step plus decode. It is the number compared with the 13.333 ms hop. Algorithmic priming, 93.333 ms, is not inside these samples.

### Context 600

| Component | p50 | p90 | p95 | p99 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rosetta encode | 12.87 | 15.39 | 17.38 | 27.99 | 13.45 |
| ARM64 encode | 3.69 | 4.99 | 5.55 | 6.54 | 4.07 |
| Rosetta temporal | 9.80 | 12.41 | 13.53 | 20.39 | 10.08 |
| ARM64 temporal | 7.77 | 10.12 | 10.68 | 12.44 | 8.00 |
| Rosetta depth | 7.90 | 9.83 | 10.56 | 12.92 | 8.10 |
| ARM64 depth | 2.90 | 3.57 | 4.29 | 4.87 | 3.08 |
| Rosetta decode | 18.78 | 21.95 | 23.69 | 30.13 | 19.48 |
| ARM64 decode | 3.13 | 4.22 | 4.39 | 5.10 | 3.36 |
| Rosetta complete wall | 49.73 | 55.74 | 61.94 | 87.38 | 51.16 |
| ARM64 complete wall | 18.26 | 21.19 | 22.38 | 25.90 | 18.53 |

Real-time factor 3.837 on Rosetta and 1.390 on ARM64. CPU, as process time over wall time, 767.2% and 779.9% of one core. Peak sampled RSS 1321840640 and 906706944 bytes.

### Context 1200

| Component | p50 | p90 | p95 | p99 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rosetta encode | 13.54 | 15.72 | 17.93 | 27.82 | 14.13 |
| ARM64 encode | 3.74 | 5.01 | 5.32 | 6.36 | 4.11 |
| Rosetta temporal | 10.99 | 13.15 | 14.50 | 22.53 | 11.42 |
| ARM64 temporal | 8.97 | 10.57 | 11.45 | 13.14 | 9.06 |
| Rosetta depth | 8.63 | 10.29 | 10.96 | 12.61 | 8.75 |
| ARM64 depth | 3.06 | 3.67 | 4.48 | 4.85 | 3.22 |
| Rosetta decode | 20.30 | 22.90 | 24.51 | 28.95 | 20.73 |
| ARM64 decode | 3.22 | 4.34 | 4.51 | 5.24 | 3.47 |
| Rosetta complete wall | 53.85 | 58.74 | 62.38 | 86.81 | 55.10 |
| ARM64 complete wall | 19.56 | 22.13 | 23.34 | 25.62 | 19.90 |

Real-time factor 4.132 on Rosetta and 1.492 on ARM64. CPU, as process time over wall time, 774.3% and 781.6% of one core. Peak sampled RSS 928751616 and 828325888 bytes.

## Partial tail

| Samples | Frames | Pending | Accounted | Matches |
| ---: | ---: | ---: | --- | --- |
| 1 | 0 | 1 | True | True |
| 100 | 0 | 100 | True | True |
| 319 | 0 | 319 | True | True |
| 320 | 0 | 320 | True | True |
| 321 | 0 | 321 | True | True |
| 2239 | 0 | 2239 | True | True |
| 2240 | 7 | 0 | True | True |
| 2241 | 7 | 1 | True | True |

A length below 2240 samples is still inside priming, so it stays pending and emits no frame. 2240 samples emit 7 frames. 2241 samples emit 7 frames and leave 1 sample pending.

After a fresh prime, the same short pushes are applied one at a time:

| Samples after prime | Emitted frames | Pending | Kept |
| ---: | ---: | ---: | --- |
| 1 | 0 | 1 | True |
| 100 | 0 | 100 | True |
| 319 | 0 | 319 | True |
| 320 | 1 | 0 | True |
| 321 | 1 | 1 | True |

A push shorter than 320 samples stays pending. 320 samples emit one frame. 321 samples emit one frame and leave 1 sample pending. Nothing was dropped to force a full hop, and nothing was zero-padded.

## Live audio

AudioQueue opened at 24000 Hz, conversion none. Non-silent input: True. Output callbacks ran: True. Quiet RMS 0.00052. Tone RMS 0.00611.

The pipeline capture requested 2.0 s. Frames 117. Dropped input chunks 32. Output underruns 23. Duplicated input chunks 0. Device gaps 0. Pending samples 0. Accounted True. Complete-frame p50 during that capture 15.79 ms. Time from the first captured sample to the first queued companion audio 142.33 ms. That interval includes waiting for the 2240-sample prime. It is not the 13.333 ms hop budget.

The weights are the untrained initializer. Speaker output is codec audio from those weights, not words.

Synthetic speed is not a realtime pass. The speaker output is not speech.

Generated 2026-12-07T10:51:06+05:30.

