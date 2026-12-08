# MD-005 decision record

The dialogue architecture is **frame-synchronous joint duplex**, configuration `d1`. It is not trained, not quantized in a real file, and not run on a phone.

| Decision | Record |
| --- | --- |
| Codec | Unchanged. EnCodec 24 kHz, 6 kbps. Checkpoint SHA-256 `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`. Adapter SHA-256 `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953`. |
| Shape | One temporal step per 13.333 ms frame for both streams. Eight depth steps write the companion codebooks. User codes come from the frozen encoder. |
| Parameters | 26,114,816 |
| Estimated neural package | 119,706,757 bytes |
| Remaining under 200,000,000 | 80,293,243 bytes |
| Full duplex on paper | Both streams share a frame index, so overlap is two active code sequences at one time. Interruption drops unplayed companion audio and keeps the KV cache. |
| Full duplex in evidence | Not shown. No training set, no listeners, no device timing. |
| Fit on a phone, in theory | The calculated `d1` load is 2,771,865,600 multiply-accumulates per second of audio, and the weight-plus-cache lines are about 125 MB before activations. The 512 MB RAM target and the 0.7 RTF target are unmet measurements. |
| Production readiness | Not claimed. Tail handling, intelligibility, mobile performance, Hinglish, and the MD-004E licence finding stay open. |

`d0` is the smaller spare configuration, 10,935,872 parameters, package 104,488,261 bytes. `d2` is 61,934,272 parameters, package 155,610,309 bytes, and its fp16 fallback would pass 200,000,000 bytes. `d1` is recommended because the fp16 fallback of those weights still fits and the depth pass is still coarse to fine.

A flattened or alternating token clock can represent two streams only by spending steps the frame clock does not have. That is why the temporal model is joint.

## Unresolved

The largest technical risk is the frozen 75 Hz clock. The model must finish one temporal step and eight depth steps for every 13.333 ms, on a mid-range phone, and nobody has timed that. The codec cannot be slowed without breaking the freeze.

The largest data risk is equal and blocks training: the project has no consented two-channel conversational recordings, no Hinglish audio, and no overlap or interruption labels. FLEURS cannot create them.

## Next milestone

**MD-006 — frame-step cost measurement.** Implement the `d1` shapes, run one temporal step and eight depth steps on dummy ids, and report desktop multiply-accumulate time and allocated bytes. Save no checkpoint. Draw no trained weights. Do not call it a mobile result. Do not start the training stages. In the same milestone, list the consent and licence gaps that still block two-channel data. Do not download a corpus or a teacher.
