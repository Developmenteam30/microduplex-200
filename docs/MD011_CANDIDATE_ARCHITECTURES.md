# MD-011 candidate architectures

Three shapes were built from the existing block classes. Every shape emits eight EnCodec codebooks, coarse to fine, with the true previous code feeding the next depth step. A parallel codebook head was not built. That schedule would drop the residual dependency inside the hop. Head dimension stays 64 so the existing RoPE width still applies. Activity heads stay 2-way and the turn head stays 4-way.

MAC figures use the repository convention: one multiply-accumulate, embeddings excluded, depth attention counted as eight full steps. Package bytes add the 93,171,529-byte EnCodec file to the weight bytes. FP16 package figures are arithmetic on those bytes. An FP16 file was not written.

| | d1 baseline | B reduced temporal | C compact |
| --- | ---: | ---: | ---: |
| Temporal layers | 8 | 4 | 4 |
| Temporal width | 512 | 384 | 256 |
| Temporal heads / KV | 8 / 4 | 6 / 2 | 4 / 2 |
| Temporal feed-forward | 1408 | 1024 | 768 |
| Depth layers | 2 | 2 | 2 |
| Depth width | 256 | 256 | 128 |
| Depth heads / KV | 4 / 2 | 4 / 2 | 2 / 1 |
| Depth feed-forward | 768 | 768 | 384 |
| Parameters | 26,114,816 | 8,641,408 | 3,982,720 |
| MACs per frame at context 1200 | 46,206,976 | 22,727,680 | 8,816,640 |
| MACs per second at 75 Hz | 3,465,523,200 | 1,704,576,000 | 661,248,000 |
| KV bytes at 150 / 600 / 1200 | 2.46M / 9.84M / 19.68M | 0.62M / 2.47M / 4.93M | 0.62M / 2.46M / 4.92M |
| FP32 neural package | 197,630,793 | 127,737,161 | 109,102,409 |
| Remaining under 200,000,000 | 2,369,207 | 72,262,839 | 90,897,591 |
| FP16 package, arithmetic | 145,401,161 | 110,454,345 | 101,136,969 |

Candidate A in the measurement set is d1 itself under FP16 and dynamic int8. FP16 failed the dtype check. Dynamic int8 of the d1 linears produced a 28,847,398-byte state file, SHA-256 recorded in `reports/md011_architecture_comparison.json`, then the file was deleted. That package total is 122,018,927 bytes. The same int8 graph was slower than FP32 on this CPU.

B cuts the temporal stack and leaves the depth stack at the d1 width, so depth time stays near 2.8 ms. C cuts both stacks. Both keep simultaneous user and companion embeddings, the shared frame clock, and the interruption path that drops unplayed companion audio without clearing the user cache.

Quality is unmeasured. Fewer layers and a narrower width can lose overlap, interruption, and long-context behavior even when the tensors still have those heads. That risk is the reason d1 was not swapped out.
