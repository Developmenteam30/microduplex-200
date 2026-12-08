# MD-011 inference architecture redesign

Verdict: `REALTIME_ARCHITECTURE_CANDIDATE_FOUND`.

On this M1, two experimental shapes, `b/fp32` and `c/fp32`, have complete-frame p50 at or under 13.333 ms at context 600 and at context 1200. The clock includes EnCodec encode, eight codebook steps, and EnCodec decode. Their p99 is still over 13.333 ms. None of the cells reached the 0.70 real-time-factor headroom. Android and iOS were not measured. The frozen d1 model was not replaced. The weights are the untrained initializer, so the timings are not speech quality.

Machine: Apple M1, 8 GB, 8 threads, native ARM64, PyTorch 2.2.2. Warmup 12, measured frames 40 per cell. Generated 2026-12-07T12:11:55+05:30.

## What this run measured

The frozen d1 path was timed again. At context 1200 the complete-frame p50 is 18.60 ms. Encode p50 is 3.52 ms, temporal 8.54 ms, depth 2.83 ms, decode 3.04 ms, and the dialogue step wall is 11.51 ms. The codec pair is about 6.6 ms before any dialogue work. That leaves about 6.7 ms of the hop for the dialogue step if the p50 is to land on 13.333 ms.

Earlier ARM64 reports remain as they were. MD-008B context 1200 complete-frame p50 was 19.56 ms. MD-009 context 1200 CPU complete-frame p50 was 22.74 ms, and temporal plus depth on MPS was 65.28 ms. This run's d1 sample is 40 frames, not those longer samples.

## Bottleneck at context 1200, this run

| Piece | d1 p50 | Where it sits |
| --- | ---: | --- |
| Encode | 3.52 ms | Codec, unchanged across shapes |
| Temporal | 8.54 ms | Largest dialogue piece on d1 |
| Depth, eight steps | 2.83 ms | Stays near 2.8 ms when the depth shape is unchanged |
| Decode | 3.04 ms | Codec, one frame |
| Dialogue step wall | 11.51 ms | Temporal plus depth plus a small loop |
| Complete frame | 18.60 ms | Encode plus step plus decode |

The separate medians sum close to the complete median, so the hop is the four kernels. The audio-callback queue is outside this cell. MPS made d1 and the compact shape slower. Dynamic int8 made d1 slower. FP16 did not run: the cached RoPE tables stay float32 and the half-width activations do not multiply with them.

## What was left in place

d1 remains 26,114,816 parameters. Dialogue SHA-256 `e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa`. Adapter SHA-256 `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953`. Checkpoint SHA-256 `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`, 93,171,529 bytes. No optimizer step and no training. Experimental shapes live in `microduplex/md011_experimental.py` and still call the MD-007 stack step.
