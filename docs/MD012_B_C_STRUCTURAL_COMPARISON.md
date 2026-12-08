# MD-012 structural comparison

Both candidates use the same block classes as d1 and the same MD-007 stack step. Eight codebooks stay sequential. Head dimension stays 64. Nothing here is a quality measurement.

| | d1 | B | C |
| --- | ---: | ---: | ---: |
| Temporal layers | 8 | 4 | 4 |
| Temporal width | 512 | 384 | 256 |
| Temporal heads / KV heads | 8 / 4 | 6 / 2 | 4 / 2 |
| Temporal feed-forward | 1408 | 1024 | 768 |
| Depth layers | 2 | 2 | 2 |
| Depth width | 256 | 256 | 128 |
| Depth heads / KV heads | 4 / 2 | 4 / 2 | 2 / 1 |
| Depth feed-forward | 768 | 768 | 384 |
| Parameters | 26,114,816 | 8,641,408 | 3,982,720 |
| MACs per frame at context 1200 | 46,206,976 | 22,727,680 | 8,816,640 |
| MACs per second at 75 Hz | 3,465,523,200 | 1,704,576,000 | 661,248,000 |
| KV bytes at 150 / 600 / 1200 | 2,473,984 / 9,846,784 / 19,677,184 | 630,784 / 2,473,984 / 4,931,584 | 622,592 / 2,465,792 / 4,923,392 |
| FP32 package with the codec | 197,630,793 | 127,737,161 | 109,102,409 |

B and C differ in two places. The temporal trunk is narrower in C (256 versus 384, four heads versus six, feed-forward 768 versus 1024). The depth stack in B is the d1 depth stack. C cuts that stack to width 128, two heads, one KV head, and feed-forward 384. Both still run eight dependent codebook steps, so codebook 7 still sees the earlier choices.

At 8 threads the measured depth p50 stays about 2.8 ms for B and about 2.25 ms for C. Temporal p50 at context 1200 is 2.21 ms for B and 1.63 ms for C. The codec pair stays near 3.5 ms encode and 3.0 ms decode for both. The extra depth cut is a small slice of the hop. The capacity consequence of that cut is unmeasured: a narrower depth stack has less room for the residual detail of the eight books. Parameter count is not evidence about that.

FP16 files were not produced. The int8 state file from MD-011 was a d1 experiment, it was slower, and it was not kept.
