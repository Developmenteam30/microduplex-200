# MD-012 architecture selection review

Frozen hashes were checked before the remeasure and again after it. Dialogue `e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa`. Adapter `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953`. EnCodec checkpoint `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`, 93,171,529 bytes. d1 still has 26,114,816 parameters. No optimizer step ran.

MD-011 had already shown B and C under the 13.333 ms p50 on this Mac, with C faster at the median and B tighter on a 40-frame p99. That p99 sample was too short to decide. This review timed 200 hops per cell.

The recommendation is candidate C, and only as the shape for a future training-readiness review. Training stays closed. The project hold, the missing duplex labels, and the missing teacher are unchanged.

What the review weighed:

| Gate | Result |
| --- | --- |
| Package under 200,000,000 bytes | B 127,737,161. C 109,102,409. d1 FP32 197,630,793. |
| Eight codebooks | Both shapes, every measured cell. |
| Complete-frame p50 at or under 13.333 ms | Both, at 8 threads and at 4 threads. |
| Complete-frame p99 at or under 13.333 ms | C at 4 threads, contexts 150, 600, and 1200. B misses it at 4 threads and context 1200. Both miss it at 8 threads. |
| Real-time factor 0.70 | C at context 150 only. Context 1200 is 0.728. |
| Duplex controls | Both keep the shared step, the heads, the cache cap, and an interrupt that clears playback only. |
| Codes | Two seeds match. Thread counts 1, 4, and 8 match. |
| EnCodec file and adapter | Unchanged. The partial hop is still pending. |
| Android and iOS | Not measured. |

FP16 and dynamic int8 were not repeated. MD-011 already showed FP16 failing a dtype check and dynamic int8 making d1 slower.
