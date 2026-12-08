# MD-017 compute feasibility

Machine: Apple M1, 8 GB RAM, native ARM64, PyTorch 2.2.2. The numbers below come from the MD-013 batch-1 cells at context 1200. Those cells ran one forward and one backward on synthetic tokens. They did not run an optimizer step, a dataloader, or an EnCodec encode of a corpus.

Measured at context 1200, batch 1:

| | CPU | MPS |
| --- | ---: | ---: |
| Forward | 0.149 s | 0.507 s |
| Backward | 0.248 s | 0.567 s |
| Process RSS after backward | 1,004,224,512 bytes | 509,362,176 bytes |
| MPS allocated |  | 79,151,104 bytes |

Parameter storage is 15,930,880 bytes. Gradients match that. Adam moments were estimated at 31,861,760 bytes and were not allocated, because no step ran. The CPU RSS is the larger measured footprint. A batch above 1 was not tried. This M1 showed that one batch-1 backward fits. It did not show that a production run fits.

Extrapolation, not a measured epoch: the CPU graph is 89.4 seconds per hour of audio, and the MPS graph is 241.7 seconds per hour of audio. MPS was slower on this shape. A 6-hour minimum set would be about 9 minutes of CPU graph time per pass if the single cell scaled, before data loading and codec encoding, which were not in the cell. Do not plan a schedule on that extrapolation alone.

Checkpoint weights for this shape were about 16 MB in the MD-013 baseline file. Adding Adam state, if a future run stores it, is the 32 MB estimate above. Five such files stay under a few hundred megabytes. That is storage, not a training-time measurement.

External GPU: none was timed and none was started. The planning assumption for a batch above 1 is a GPU with at least 16 GB of memory, so the activations and the optimizer state have room past this laptop's 8 GB. That is not a benchmark.
