# MD-012 final decision

Verdict: `C_SELECTED_FOR_TRAINING_REVIEW`.

Candidate C is the provisional shape to take into a later training-readiness review. This does not authorize training, does not replace frozen d1, and does not say the phone build is ready.

The deciding measurement is the complete frame, codec included, on this M1 with 4 PyTorch threads and 200 timed hops after 30 warmup hops. Candidate C p99 is 9.75 ms at context 150, 9.73 ms at context 600, and 10.55 ms at context 1200. The slowest hop in those three cells is 11.87 ms. The same inputs produce the same eight codes at 1, 4, and 8 threads.

Candidate B under the same 4-thread setting still has a context-1200 p99 of 19.79 ms. At 1 thread its context-1200 p99 is 12.86 ms, inside the hop, with less margin than C.

Eight threads, the MD-011 setting, still misses p99 for both. Candidate C at context 600 on 8 threads recorded one hop of 81.81 ms. Turning the collector off during the timed window did not remove that tail. The tail moves with the thread count. It is scheduling jitter, and the 4-thread schedule is the one that holds the hop.

The preferred 0.70 real-time factor is 9.333 ms. Candidate C meets it at context 150, where the mean is 9.33 ms and the factor is 0.699. Context 600 is 0.706 and context 1200 is 0.728.

The EnCodec remainder is still pending. Zero-fill still disagrees with the offline decode. Android and iOS were not measured. The weights are the untrained initializer.

d1 stays the recoverable baseline: 26,114,816 parameters, dialogue SHA-256 `e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa`.
