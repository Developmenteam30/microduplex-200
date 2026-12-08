# MD-010 local hardware feasibility

Machine arm64, Python 3.12.16, PyTorch 2.2.2. Each cell is a fresh process, one forward and one backward, synthetic ids, no optimizer step.

| Device | Length | Status | Forward s | Backward s | Parameters changed | RSS bytes | MPS allocated |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| cpu | 150 | measured | 0.073 | 0.114 | 0 | 637206528 | — |
| cpu | 600 | measured | 0.260 | 0.346 | 0 | 1195589632 | — |
| cpu | 1200 | measured | 0.540 | 0.790 | 0 | 2127200256 | — |
| mps | 150 | measured | 0.368 | 4.762 | 0 | 597671936 | 223754496 |
| mps | 600 | measured | 0.513 | 0.967 | 0 | 494501888 | 243827456 |
| mps | 1200 | measured | 0.832 | 1.001 | 0 | 446496768 | 274325760 |

Lengths 150, 600, and 1200 are the temporal sequence, which is also the KV context at the last frame. RSS is the process footprint. The MPS column is device memory after the backward. The 4.762 s MPS backward at length 150 is the first cell on that device and includes shader setup. Android and iOS were not measured. A successful backward on this laptop is a memory measurement, not a training approval.
