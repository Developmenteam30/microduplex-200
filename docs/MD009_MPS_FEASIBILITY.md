# MD-009 Apple MPS feasibility

Verdict: `MPS_NO_MATERIAL_IMPROVEMENT`.

A material gain is a 10% drop in complete-frame p50 at both contexts. CPU context 1200 p50 is 22.74 ms. The fastest placement at that context is cpu/cpu at 22.74 ms.

Android and iOS performance remain unverified. This run did not train a model and did not write a checkpoint. The native ARM64 environment and the earlier reports were left in place. MPS was not treated as finished work until `torch.mps.synchronize()` returned.

## Compatibility

PyTorch 2.2.2 on 3.12.16 arm64, proc_translated 0. MPS available: True. Parameter count 26114816.

The stack path uses embeddings, linear layers, RMSNorm, cached RoPE, a preallocated KV cache, and scaled-dot-product attention after repeating K and V. Those dialogue ops ran on MPS. The code buffer inside `step_variant` is allocated on CPU, and the script copies it back onto the dialogue device. RoPE tables in this process follow the table device. `microduplex/md007_kernels.py` was not edited.

EnCodec did run on MPS. One 2240-sample encode took 6755 ms and returned codes of shape [1, 8, 7]. That is a compatibility result, not a realtime codec path. The timed comparisons keep EnCodec on CPU.

## Equivalence against CPU fp32

The split step matches `step_variant` on CPU: True. Hidden and head tolerance stays atol 1e-05 and rtol 1e-05. Codes are exact or they are rejected.

mps_dialogue: codes equal True. Largest hidden max abs 2.980e-08. KV max abs 0.00000001. KV frames [4, 4, 4, 4, 4, 4, 4, 4].
cpu_temporal_mps_depth: codes equal True. Largest hidden max abs 0.000e+00. KV max abs 0.00000000. KV frames [4, 4, 4, 4, 4, 4, 4, 4].
mps_temporal_cpu_depth: codes equal True. Largest hidden max abs 2.980e-08. KV max abs 0.00000001. KV frames [4, 4, 4, 4, 4, 4, 4, 4].

## Isolated dialogue step

Warmup 20, measured 100. Component clocks come from inside the step. Complete is the synced wall around the whole step.

| Placement | Context | Temporal p50 | Depth p50 | Complete p50 | p90 | p95 | p99 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu | 600 | 6.95 | 3.10 | 10.35 | 12.16 | 12.67 | 13.41 | 10.55 |
| cpu | 1200 | 10.39 | 2.94 | 13.59 | 15.27 | 15.78 | 16.54 | 13.61 |
| mps | 600 | 37.90 | 37.24 | 75.19 | 79.74 | 81.19 | 84.06 | 75.77 |
| mps | 1200 | 16.23 | 34.89 | 51.28 | 52.36 | 52.77 | 54.15 | 51.19 |

## Hybrid complete frame

Encode and decode stay on CPU. The dialogue placement is the only change. Complete wall is encode plus the synced dialogue step plus decode.

| Temporal | Depth | Context | Encode p50 | Temporal p50 | Depth p50 | Decode p50 | Complete p50 | p99 | RTF |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cpu | cpu | 600 | 3.59 | 5.82 | 2.79 | 3.01 | 16.34 | 21.06 | 1.240 |
| cpu | cpu | 1200 | 4.44 | 10.60 | 2.83 | 3.96 | 22.74 | 33.43 | 1.689 |
| mps | mps | 600 | 4.20 | 23.23 | 39.72 | 3.68 | 72.24 | 239.35 | 7.020 |
| mps | mps | 1200 | 4.01 | 17.81 | 38.66 | 3.24 | 65.28 | 79.25 | 4.960 |
| cpu | mps | 600 | 4.35 | 6.69 | 41.20 | 3.60 | 55.95 | 72.43 | 4.281 |
| cpu | mps | 1200 | 3.89 | 8.70 | 43.99 | 3.36 | 60.93 | 66.24 | 4.584 |
| mps | cpu | 600 | 4.12 | 28.85 | 3.97 | 3.44 | 40.86 | 186.63 | 4.815 |
| mps | cpu | 1200 | 4.28 | 27.69 | 4.34 | 3.60 | 40.51 | 56.33 | 3.080 |

## Partial tail

| Samples | Frames | Pending | Accounted | Discarded |
| ---: | ---: | ---: | --- | --- |
| 1 | 0 | 1 | True | False |
| 100 | 0 | 100 | True | False |
| 319 | 0 | 319 | True | False |
| 320 | 0 | 320 | True | False |
| 321 | 0 | 321 | True | False |
| 2239 | 0 | 2239 | True | False |
| 2240 | 7 | 0 | True | False |
| 2241 | 7 | 1 | True | False |

A remainder shorter than one hop stays in the encoder pending buffer. Flush does not pad it, because a zero pad does not reproduce the official EnCodec tail.

## Live audio

The harness ran the fastest valid placement, `cpu/cpu`.

Opened at 24000 Hz. Frames 77. Dropped input chunks 33. Underruns 23. Pending 0. Complete p50 17.33 ms. First captured sample to first queued companion audio 123.55 ms. That interval includes the 93.333 ms prime and is not the hop budget. The output is not speech. A separate RSS sample was not taken in that 1.5 s window.

Generated 2026-12-07T11:22:22+05:30.

