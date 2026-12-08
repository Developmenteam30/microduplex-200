# MD-005 duplex runtime

Everything in this note is a schedule and a target. Nothing here was timed on a phone or on the desktop. Desktop codec timings from MD-004C are codec timings only.

## Clock

One model step is one EnCodec frame: 320 samples, 13.333 ms, 75 steps per second of audio. The temporal transformer runs once. The depth transformer runs eight times for the companion codes. The user codes are appended from the encoder and do not take a depth pass on device.

Steady state batches one frame. If the device falls behind, it may batch up to three frames, 40 ms, which is the codec chunk that kept real time on the desktop CPU in MD-004C. That burst adds latency. It is not a second operating mode we have measured.

## What happens every frame

1. The adapter accepts new user PCM. After the documented codec fill, it emits a frame of eight user ids.
2. Those ids, the previous companion ids, the role vectors, and the language id form one temporal input.
3. The temporal model updates a single sliding KV cache and returns `h_t`.
4. Label heads read `h_t`: user activity, companion activity, turn mode.
5. The depth model writes eight companion ids unless step 6 cancels them.
6. The frozen decoder turns those ids into PCM and the playout buffer takes them.

Both streams exist at index `t`. Overlap is both activity heads on, with real codes on both sides. Silence is a quiet EnCodec frame, not a missing timestep. A missing timestep would shift the alignment.

## Interruption and backchannels

An interruption decision is two consecutive user-active frames while the companion turn mode is hold or take-floor. The playout buffer drops companion audio that has not been played. The KV cache keeps the frames already committed, including the user's incoming speech. The following companion frames are yield frames until the turn head says otherwise. The cache is not cleared, and the call does not restart.

A backchannel is the turn head saying backchannel while the user activity head stays on. Companion codes are still generated and played. They do not flip the turn head to take-floor.

Resumption after the user activity head falls is the next sampled companion frame. There is no separate "start of response" token to wait for.

## Delay targets

MD-004C records the codec's algorithmic lookahead as 93.33 ms (2,240 samples) and the end-to-end algorithmic delay at the 40 ms desktop chunk as 120 ms. Steady-state future samples are 0. This design adds one dialogue frame, 13.333 ms, after a user frame exists, because companion frame `t` is a function of user frame `t`.

Calculated floor, not a measured conversation latency: 120 ms of codec delay plus 13.333 ms of model alignment, 133.333 ms, before companion codes exist, and then one decoder frame. Compute time sits on top of that floor. If a step overruns 13.333 ms, the overrun stacks.

| Target | Value | Status |
| --- | --- | --- |
| Maximum acceptable algorithmic delay | 133.333 ms before codes, from the sum above | calculated from the codec record plus one frame |
| First companion audio on a phone | 300 ms from user speech onset | target |
| Real-time factor | 0.7 or lower, so a 13.333 ms frame finishes in 9.3 ms | target |
| Process RAM | 512 MB peak | target |
| Context | 8 seconds (600 frames), hard cap 16 seconds (1,200 frames) | design |

The 30-minute call requirement is a sliding window. The cache drops the oldest frame. It does not end the call when a fixed buffer fills.

## Calculated work for `d1`

Context for the attention term is 600 frames. Multiply-accumulates count each linear weight once per step, plus `2 * width * context` for the attention scores and the weighted values.

| Piece | Per second of audio |
| --- | ---: |
| `d1` total | 2,771,865,600 |
| `d0` total | 1,236,556,800 |
| `d2` total | 7,080,576,000 |

To hold RTF 0.7, `d1` needs about 3.96e9 sustained multiply-accumulates per second. That number is the requirement the device has to meet. No Android or iOS chip was timed. A desktop codec RTF is not this number.

## Calculated memory for `d1`

| Resident piece | Bytes | Notes |
| --- | ---: | --- |
| Dialogue int8 weights | 26,114,816 | parameters only |
| Scales, metadata, reserve | 420,412 | from the budget note |
| EnCodec checkpoint, if mapped as stored | 93,171,529 | fp32 file, not an int8 rewrite |
| KV cache, 8 seconds, fp16 | 4,915,200 | 8 layers, KV width 256, 600 frames, key and value |
| KV cache at the 16-second cap | 9,830,400 | same formula |

Those four weight and cache lines sum to about 125 MB at an 8-second context. Activations, the adapter's convolution and LSTM state, and the decoder workspace are not in that sum. They have to fit inside the 512 MB target. MD-004 desktop RSS peaks were full-process desktop measurements, including long tensors, and are not a phone budget.

The encoder and the temporal step can run as the user frame arrives. The depth steps and the decoder run on the same frame only when the turn logic still wants companion audio. Cancellation skips the decoder for the dropped frames. It does not skip the temporal step, because the user audio still has to enter the cache.
