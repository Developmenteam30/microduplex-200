# MD-004D stability results

Adapter unchanged. Chunks inside the long sessions were 1,920 samples (80 ms), so each duration landed on a hop. Comparison with offline is the first 10 s of each session, not a full 30-minute offline forward.

| Session | Audio | Output length | Pending | Non-finite | 10 s correlation | RSS change | Sampled peak RSS | Wall |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Continuous speech | 5 min | matches | 0 | 0 | 1.000 | −47,108,096 | 1,250,222,080 | 157 s |
| Speech then silence | 15 min | matches | 0 | 0 | 1.000 | −296,615,936 | 1,205,043,200 | 492 s |
| Speech, silence, speech | 30 min | matches | 0 | 0 | 1.000 | −3,264,512 | 914,956,288 | 1,037 s |

RSS did not climb for the whole half hour. It fell while the 15-minute session ran into silence, and on the 30-minute session it fell to 530,231,296 bytes at the midpoint and returned to 899,301,376 bytes when speech resumed. That is the speech working set, not a linear leak. It is not a constant footprint.

Twenty resets of one session, each followed by a full 2 s clip, matched offline (minimum correlation 1.000, length matched, pending 0). An abandoned session did not change a later session on the same clip. Two interleaved sessions matched offline with a maximum absolute error of 1.2e-7.

The half-hour run does not remove the partial-chunk limit. A 60 s stream plus 200 samples still held those 200 samples after `flush`.
