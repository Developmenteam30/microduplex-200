# MD-008A Mac real-time speech

Verdict: `MAC_REALTIME_FAIL`.

Live audio ran. cache-1200 complete-frame p50 is 52.99 ms, past the 13.333 ms hop; cache-1200 real-time factor is 4.02; the final partial hop stays pending; the speaker callback underran 25654 times; untrained weights do not demonstrate backchannels or turn-taking.

Android and iOS performance remain unverified. This run did not train a model and did not write a checkpoint.

## Machine

MacBookAir10,1, Apple M1, 8 logical CPUs, 8589934592 bytes of memory. macOS 26.5.2. Python 3.12.13 reports `x86_64` and the executable is `Mach-O 64-bit executable x86_64`. `sysctl.proc_translated` inside this process is 1. PyTorch 2.2.2, 8 threads, MKLDNN True.

Default input: MacBook Air Microphone, channels 1, current sample rate 48000. Default output: MacBook Air Speakers, channels 2, current sample rate 48000.

## What stayed fixed

Parameter count 26114816. Dialogue SHA-256 `e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa`. Adapter SHA-256 `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953`. Checkpoint SHA-256 `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`. Historical MD-005, MD-006, and MD-007 files were unchanged: True. Frozen code hashes matched before and after the run: True.

The dialogue step is the MD-007 `stack` path. `GroupedAttention.forward` still contains `repeat_interleave`: True.

Neural package used for the budget is the measured checkpoint file, 93171529 bytes, plus the existing MD-005 int8 dialogue estimate of 26535228 bytes. Sum 119706757 bytes. Limit 200000000 bytes. This process holds FP32 weights. That RSS figure is not the download package.

## Clocks, kept separate

Algorithmic priming is 93.333 ms. That is 2240 samples at 24 kHz, before any companion frame can be produced.

One codec hop is 13.333 ms. The deadline for one complete frame of computation is the same number.

The AudioQueue path allocates 3 buffers of one hop. Each buffer is 13.333 ms at 24 kHz. Those buffers are device delay. They are not added into the compute figures below.

## Partial tail

A 100-sample fragment produced 0 frames. Pending samples after flush: 100. Accounted: True. The fragment is still pending. This blocker is unsolved.

## Synthetic frame time

Each measured row is one hop after the priming burst and after 20 discarded warmup hops. Encode time for a hop is the streaming-encoder call. Temporal and depth times come from the stack step. Decode time is one EnCodec frame. Complete time is the sum of those four. It is not the device buffer.

| Window | p50 | p90 | p95 | p99 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short context encode | 12.20 | 13.96 | 14.39 | 14.88 | 12.33 |
| Short context temporal | 6.47 | 7.93 | 8.76 | 9.98 | 6.57 |
| Short context depth | 7.58 | 9.18 | 10.65 | 12.62 | 7.79 |
| Short context decode | 18.10 | 20.20 | 20.60 | 22.55 | 18.33 |
| Short context complete | 44.60 | 49.02 | 50.68 | 52.04 | 45.03 |
| Cache 1200 encode | 13.49 | 14.63 | 14.95 | 15.49 | 13.54 |
| Cache 1200 temporal | 10.53 | 12.16 | 12.60 | 14.03 | 10.76 |
| Cache 1200 depth | 8.60 | 10.27 | 10.99 | 12.69 | 8.82 |
| Cache 1200 decode | 20.29 | 21.81 | 23.22 | 24.28 | 20.41 |
| Cache 1200 complete | 52.99 | 56.82 | 57.95 | 63.73 | 53.54 |

Short-context real-time factor 3.377 over 200 frames, ending at cache 227. Filled-cache real-time factor 4.015 over 200 frames, ending at cache 1200. Prime-burst compute, with all 2240 samples already in memory, was 1234.56 ms and emitted 7 frames. One-frame decode p50 at cache 1200 is 20.29 ms.

## Live device

AudioQueue opened at 24000 Hz with no Python resampling. The probe reported a non-silent input. Tone RMS was not written because the process was killed. Input callbacks over the live trend, counted as processed frames plus dropped chunks: 32863. Output callbacks ran: the underrun counter moved the whole time.

The live trend was requested for 1800 s and was stopped at 438.2 s. Frames 7185. Captured audio, from those callbacks at one hop each, 438.17 s. Dropped input chunks 25678. Duplicated input chunks 0. Device input gaps 0. Output underruns 25654. Max input queue 8. Max output queue 0. Pending samples at the last sample: 0. Flush had not run, so the final accounting flag was not recorded.

The first-audio timestamps were still inside the killed process and were not saved. Algorithmic priming remains 93.333 ms and one device buffer remains 13.333 ms. Those are not compute times.

## Duplex controls

The seven situations were exercised on the control path. The weights are the untrained initializer, so activity and turn values are not backchannels or turn-taking.

User audio while the companion playback was empty produced 11 frames, and companion audio was generated: True. A silent user stretch produced 3 frames. Both code tensors are present on a step: True. An interrupt dropped 2560 unplayed samples in 0.043 ms. Cache frames stayed 14 and the frame index was unchanged: True. Recovery produced 2 frames. Two further interrupts ran, then 1 more frames. Pending samples after the partial fragment: 100.

Codebook steps 8. Codes in 0..1023: True. User activity shape [1, 2]. Companion activity shape [1, 2]. Turn mode shape [1, 4].

Semantic backchannel: False. Semantic turn-taking: False. The d1 weights are the untrained initializer. Activity and turn heads run, but their values are not conversational behavior.

Two streams in one step are not a full-duplex result.

## Memory and latency trend

Requested wall time 1800.0 s. Source: live_device.
Playback was stopped at 18:23 IST. The speaker was emitting noise, not words. The live trend had reached 438 s of the requested 1800 s. The weights are untrained, so the companion output is not speech.

Samples: 29. Span 15.0 s to 438.2 s. RSS from 648003584 to 565260288 bytes. Peak sampled RSS 732708864 bytes. The killed process did not record `ru_maxrss`. Complete-frame p50 moved from 50.47 ms to 59.97 ms. Pending samples at the end: 0. Dropped input chunks at the end: 25678.

| t (s) | RSS bytes | CPU % of one core | frames | cache | pending | input queue | dropped input | underruns | complete p50 | complete p95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15.0 | 648003584 | 740.4 | 289 | 289 | 0 | 8 | 830 | 807 | 50.47 | 57.00 |
| 75.4 | 732708864 | 747.4 | 1382 | 1200 | 0 | 8 | 4261 | 4239 | 55.67 | 60.26 |
| 150.7 | 614981632 | 743.4 | 2645 | 1200 | 0 | 8 | 8652 | 8630 | 57.09 | 61.66 |
| 226.1 | 642330624 | 748.4 | 3930 | 1200 | 0 | 8 | 13021 | 12997 | 56.93 | 61.80 |
| 301.6 | 515334144 | 742.4 | 5130 | 1200 | 0 | 8 | 17482 | 17459 | 61.47 | 75.31 |
| 377.9 | 522469376 | 723.3 | 6216 | 1200 | 0 | 8 | 22119 | 22093 | 61.78 | 67.87 |
| 438.2 | 565260288 | 725.2 | 7185 | 1200 | 0 | 8 | 25678 | 25654 | 59.97 | 67.74 |

Output underruns mean the speaker callback played silence because the companion queue was empty. Playback was not click-free when that count is above zero.

Generated 2026-12-03T18:26:42+05:30. Git HEAD `884dad746fccd0ff8978a6262ebc995be37bbce8`.

