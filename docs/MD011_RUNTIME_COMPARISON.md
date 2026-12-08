# MD-011 runtime comparison

Native ARM64 CPU unless the device column says MPS. Complete frame is encode plus the synced dialogue step plus decode. Dialogue-only is the step wall. Eight codebooks were produced in every measured cell. Real-time factor uses the mean complete time divided by 13.333 ms. The 0.70 factor is 9.333 ms and was not met.

| Shape | Device | Precision | Context | Encode p50 | Dialogue p50 | Decode p50 | Complete p50 | p99 | RTF |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| d1 | cpu | fp32 | 150 | 3.51 | 8.11 | 3.01 | 15.36 | 18.41 | 1.174 |
| d1 | cpu | fp32 | 600 | 3.52 | 8.98 | 3.01 | 16.33 | 22.59 | 1.270 |
| d1 | cpu | fp32 | 1200 | 3.52 | 11.51 | 3.04 | 18.60 | 23.03 | 1.403 |
| b | cpu | fp32 | 150 | 3.83 | 4.36 | 3.09 | 11.80 | 17.96 | 0.915 |
| b | cpu | fp32 | 600 | 3.51 | 4.77 | 3.00 | 11.96 | 14.61 | 0.911 |
| b | cpu | fp32 | 1200 | 3.53 | 5.01 | 3.05 | 12.64 | 15.39 | 0.956 |
| c | cpu | fp32 | 150 | 3.86 | 3.37 | 3.02 | 10.92 | 14.77 | 0.828 |
| c | cpu | fp32 | 600 | 3.53 | 3.57 | 3.05 | 10.62 | 15.32 | 0.847 |
| c | cpu | fp32 | 1200 | 3.81 | 4.14 | 3.02 | 11.57 | 20.19 | 0.904 |
| d1 | cpu | int8 | 600 | 3.72 | 23.26 | 3.10 | 31.51 | 42.73 | 2.456 |
| d1 | cpu | int8 | 1200 | 3.72 | 30.20 | 3.52 | 38.14 | 42.36 | 2.800 |
| d1 | mps | fp32 | 600 | 3.67 | 52.66 | 3.17 | 60.25 | 64.40 | 4.507 |
| d1 | mps | fp32 | 1200 | 3.82 | 57.59 | 3.25 | 64.60 | 82.08 | 4.873 |
| c | mps | fp32 | 600 | 4.54 | 44.03 | 3.63 | 52.51 | 56.28 | 3.975 |
| c | mps | fp32 | 1200 | 4.22 | 45.50 | 3.54 | 53.33 | 56.79 | 4.029 |

FP16 d1 failed before a timing sample: `expected m1 and m2 to have the same dtype, but got: float != c10::Half`.

CPU time during the measured window sat near 760% of one core on the compact smoke cell, with 8 PyTorch threads. RSS in the full cells is the child process high-water mark and stays under about 2.4 GB. MPS device time dominates the step. The codec stayed on CPU in every cell.

ONNX Runtime and coremltools are not installed. A single linear traced with TorchScript. The stateful eight-step loop was left in PyTorch.

B at context 1200 is the tighter tail: p50 12.64 ms, p99 15.39 ms. C is the lower median: p50 11.57 ms, p99 20.19 ms. Both medians sit under 13.333 ms at context 600 and 1200. Both p99 figures sit over it. With 40 samples, p99 is a coarse tail, not a proof that a long session avoids underruns.

The codec floor, about 6.6 ms of encode plus decode, is why 0.70 real-time factor was out of reach for these shapes. A faster dialogue stack cannot move that codec pair.
