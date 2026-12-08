# MD-012 latency stability

Environment: Apple M1, 8 GB, native ARM64, PyTorch 2.2.2, 8 logical CPUs. Each cell is its own process. Warmup 30 hops, then 200 measured hops. The cache is filled to the named context before the warmup. Complete time is encode plus the dialogue step plus decode. Dialogue-only figures are listed beside it.

## Eight PyTorch threads

| Shape | Context | p50 | p90 | p95 | p99 | Max | Mean | Std | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 150 | 11.69 | 13.66 | 14.34 | 16.17 | 16.67 | 11.90 | 1.32 | 0.893 |
| B | 600 | 12.11 | 13.60 | 13.84 | 15.53 | 15.93 | 12.15 | 1.06 | 0.911 |
| B | 1200 | 12.52 | 14.39 | 15.33 | 17.53 | 17.85 | 12.75 | 1.34 | 0.956 |
| C | 150 | 10.68 | 12.36 | 12.90 | 14.34 | 14.49 | 10.77 | 1.13 | 0.808 |
| C | 600 | 10.82 | 12.64 | 13.55 | 23.41 | 81.81 | 11.46 | 5.30 | 0.859 |
| C | 1200 | 11.45 | 13.06 | 13.77 | 14.80 | 16.40 | 11.54 | 1.17 | 0.865 |

The MD-011 picture, C faster at p50 and worse at p99, does not hold once the sample is 200 hops. At context 1200, C p99 is 14.80 ms and B p99 is 17.53 ms. The bad C tail in this run is context 600: one hop reached 81.81 ms and the standard deviation rose to 5.30 ms.

On the slowest 5 percent of context-1200 hops, encode p50 moves from about 3.5 ms to about 4.7–5.4 ms and the dialogue step moves with it. Depth does not uniquely explain the spike. CPU time sits near 780 percent of one core, so the 8 worker threads are busy inside a 13 ms hop and collide with the codec.

## Thread schedule

Codes for six identical steps match at 1, 4, and 8 threads for both shapes.

| Shape | Threads | Context | p50 | p99 | Max | Std | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 4 | 150 | 9.31 | 9.75 | 10.20 | 0.10 | 0.699 |
| C | 4 | 600 | 9.40 | 9.73 | 10.81 | 0.13 | 0.706 |
| C | 4 | 1200 | 9.67 | 10.55 | 11.87 | 0.25 | 0.728 |
| B | 4 | 600 | 10.52 | 10.68 | 10.74 | 0.06 | 0.789 |
| B | 4 | 1200 | 11.06 | 19.79 | 21.16 | 1.33 | 0.849 |
| C | 1 | 1200 | 10.17 | 11.50 | 11.93 | 0.24 | 0.767 |
| B | 1 | 1200 | 11.47 | 12.86 | 13.10 | 0.26 | 0.865 |

Four threads is the schedule that keeps C inside the hop from p50 through the max at every measured context. B at four threads still throws a context-1200 hop out to 21.16 ms. One thread keeps both inside the hop at context 1200, with C ahead. Disabling the collector for the timed window, while leaving 8 threads, left the p99 at 18.03 ms for B and 16.43 ms for C.

Component p50 at 8 threads and context 1200: B encode 3.48, temporal 2.21, depth 2.82, dialogue wall 5.13, decode 3.03. C encode 3.51, temporal 1.63, depth 2.26, dialogue wall 3.94, decode 3.02. RSS for these cells stays under about 500 MB.

The 0.70 factor is met only by C at context 150. Context 1200 remains 0.728, which is 9.71 ms mean against a 9.333 ms headroom target. The codec pair is still about 6.5 ms of that.
