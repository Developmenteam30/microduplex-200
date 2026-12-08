# MD-006 frame-step measurement

Verdict: `DESKTOP_FRAME_BUDGET_FAIL`.

This is a desktop CPU timing of an untrained d1 forward pass. It is not an Android or iOS result, and the weights are not trained.

## Model

Parameter count 26,114,816 matches the MD-005 d1 total. Initialization seed 20261203, normal noise scaled by 0.02. No checkpoint was written.

Frozen checkpoint SHA-256 `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf` and adapter SHA-256 `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953` matched before and after the run.

## Clock

One frame is 13.333333 ms. The gate uses the median complete step (temporal step plus eight depth steps) at context 600 and context 1,200. A miss at either context is a fail. Shorter contexts are reported and do not override a miss at the working context.

| Context | Temporal median | Depth median | Complete median | Mean | Std | p90 | p95 | p99 | Frames/s | Within frame |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 6.88 | 9.94 | 16.80 | 17.30 | 2.03 | 20.12 | 21.44 | 23.97 | 57.79 | no |
| 150 | 7.84 | 9.87 | 17.74 | 18.34 | 3.30 | 21.27 | 22.71 | 26.11 | 54.53 | no |
| 600 | 9.61 | 10.03 | 19.81 | 20.35 | 2.75 | 23.40 | 25.50 | 30.49 | 49.14 | no |
| 1200 | 12.27 | 11.09 | 23.61 | 24.21 | 3.29 | 27.53 | 29.45 | 40.85 | 41.31 | no |

At context 600 the median complete step is 19.81 ms (+6.47 ms against the frame, 1.49 times the frame).
At context 1,200 the median is 23.61 ms (+10.28 ms against the frame, 1.77 times the frame).
At context 600 the depth pass is the slower half: temporal median 9.61 ms, depth median 10.03 ms (1.29 ms average per codebook step). The depth time barely changes with context, which fits eight sequential launches rather than the attention width. The temporal median grows from the short-context run to context 1,200, and at 1,200 it is the slower half.

## MACs

A MAC is one multiply-accumulate. It is not a FLOP. Each attention term is `2 * width * context` per layer: the scores and the weighted values. Temporal attention is that cost times 8 layers. Depth attention is that cost times 2 layers. MD-005 applied each attention term once, so its 2,771,865,600 figure is low by the missing layers. The d1 shapes were not changed. Wall-clock times below are a fresh measurement. They were not scaled to this count.

| Piece at context 600, fixed depth context 8 | MACs |
| --- | ---: |
| Temporal linear | 23,728,128 |
| Temporal attention | 4,915,200 |
| Depth linear, eight steps | 12,582,912 |
| Depth attention, eight steps | 65,536 |
| Frame | 41,291,776 |
| Per second at 75 Hz | 3,096,883,200 |

The corrected 75 Hz total is 3,096,883,200. MD-005 recorded 2,771,865,600. The difference is 325,017,600 MACs per second, an accounting correction.

Causal depth attention uses contexts 1 through 8 instead of 8 on every step. That lowers the frame by 28,672 MACs, 2,150,400 MACs per second. No device counter measured retired MACs.

## Memory

FP32 parameter storage is 104,459,264 bytes. The int8 dialogue estimate from MD-005 remains 26,535,228 bytes, and the full neural estimate with the frozen checkpoint remains 119,706,757 bytes. This process is holding FP32 weights. That is not the downloadable package, and runtime libraries are not part of the neural budget.

PyTorch on CPU does not expose a CUDA-style allocated or reserved counter, so peak reserved is unavailable and temporary activations are not split out of the process RSS. Parameter bytes and KV bytes below are exact tensor sizes. RSS is the process figure from `ps`, sampled during the measured frames.

| Context | KV cache FP32 bytes | Sampled RSS bytes |
| ---: | ---: | ---: |
| 1 | 16,384 | 362,373,120 |
| 150 | 2,457,600 | 367,087,616 |
| 600 | 9,830,400 | 422,817,792 |
| 1200 | 19,660,800 | 522,866,688 |

## Machine

Apple M1, macOS-26.5.2-x86_64-i386-64bit, Python 3.12.13 (64bit, machine x86_64), PyTorch 2.2.2. Device cpu, precision fp32, threads 8, MKLDNN True. Rosetta: True. Compilation was not used. Command: `/Users/raghunathsingh/Projects/Proposal-Maker/AI-Practice/microduplex-200/.venv/bin/python benchmarks/md006_frame_step.py`. Git HEAD `884dad746fccd0ff8978a6262ebc995be37bbce8`.

The d1 dimensions were not reduced after this result.
