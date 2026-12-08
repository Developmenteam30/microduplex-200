# MD-013 local hardware feasibility

Machine: Apple M1, macOS arm64, 8 logical CPUs, 8,589,934,592 bytes of RAM, native ARM64, PyTorch 2.2.2, 4 PyTorch threads. Each cell is one synthetic batch of size 1. The weights were compared before and after backward. Every cell changed 0 parameters. No optimizer step ran.

Parameter storage is 15,930,880 bytes. Gradients after a labeled backward are another 15,930,880 bytes. An Adam-style pair of FP32 moments would be about 31,861,760 bytes. That moment figure is an estimate. The optimizer was not constructed and was not stepped.

Process RSS is the macOS high-water mark for that process.

| Device | Length | Forward s | Backward s | RSS after backward | MPS allocated |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 150 | 0.023 | 0.054 | 303,611,904 |  |
| CPU | 600 | 0.070 | 0.106 | 578,043,904 |  |
| CPU | 1200 | 0.149 | 0.248 | 1,004,224,512 |  |
| MPS | 150 | 1.327 | 1.092 | 500,432,896 | 38,382,080 |
| MPS | 600 | 0.375 | 0.968 | 383,696,896 | 56,524,288 |
| MPS | 1200 | 0.507 | 0.567 | 509,362,176 | 79,151,104 |

The first MPS cell includes device warmup. Later MPS cells are still slower than the CPU cells. CPU context 1200 is the largest process footprint here, about 1.00 GB, and it fits in this machine for a single batch.

Activation memory is inside that RSS number. It was not split out of the allocator. A dataloader, the EnCodec encode of real audio, and an optimizer step were not in the cell. A single backward does not show that an epoch fits, and it does not show that a long context with a real batch schedule fits. If a later authorized run exceeds this 8 GB machine, it needs a separate training machine with more RAM. That machine was not started.
