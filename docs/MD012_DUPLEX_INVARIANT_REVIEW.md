# MD-012 duplex invariant review

These are structural checks on the untrained initializer. They do not show backchannels, barge-in quality, or turn-taking.

Both B and C take the user codes and the previous companion codes in one stack step, on one frame index. Each step returns eight companion codes in `[1, 8]`, a user-activity head `[1, 2]`, a companion-activity head `[1, 2]`, and a turn head `[1, 4]`. A second model with the same seed produces the same codes.

The cache cap was set to 8. After 10 steps the cache length is 8. A fresh cache reports 0 frames. A playback buffer holding 640 samples was cleared. The cache length stayed 8. The frame counter used by the check stayed at 10. The dropped audio is the unplayed companion buffer. The user stream lives in the cache, and that cache was not rebuilt.

Semantic backchannel: false. Semantic turn-taking: false.

Neither shape calls a different codec finalizer. The streaming adapter is the frozen one, and its hash matched before and after this review.
