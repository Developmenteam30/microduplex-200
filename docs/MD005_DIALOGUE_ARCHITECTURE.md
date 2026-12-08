# MD-005 dialogue architecture

Status: designed, not trained. EnCodec 24 kHz at 6 kbps stays the codec. This note does not select a trained dialogue checkpoint and does not say the product is ready.

Hashes checked before this design was written:

| Asset | SHA-256 | Result |
| --- | --- | --- |
| `encodec_24khz-d7cc33bc.th` (93,171,529 bytes) | `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf` | match |
| `microduplex/encodec_stream.py` | `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953` | match |

No weights were drawn. The codec file and the adapter were not edited. Runtime libraries are not neural assets.

The product still requires offline Hindi, English, and Hinglish, with both people able to speak at once. A chain of ASR, a text model, and TTS is not that system: it has one speaker at a time and a text bottleneck between them.

MD-002 sketched a 12.5 Hz student codec. MD-004G later froze this EnCodec clock instead. The dialogue model below uses the frozen clock: 75 frames per second, 320-sample hop, 13.333 ms, eight codebooks, 1,024 entries, layout `[batch, 8, frames]`.

## Recommended shape

**Frame-synchronous joint duplex transformer.** One temporal step per EnCodec frame sees both streams. A small depth transformer then writes the companion's eight codebook ids, coarse to fine. The user ids come from the frozen encoder. They are not sampled.

This is the joint time model (approach A) with a persistent KV state (approach D). Stream-specific label heads (approach C) mark activity and turn type. The temporal axis is not an interleaved token schedule (approach B). Interleaving is used only inside the eight-step depth pass.

## How a frame is built

At frame `t`:

- User vector: sum of eight lookups, `E[user[t, k]] + C[k]`, plus the user role vector.
- Companion vector: the same sum for the companion codes of frame `t-1`, plus the companion role vector.
- Language vector: one of Hindi, English, Hinglish, unspecified.
- Position: rotary position on the frame index. No learned timestamp table.

`E` has 1,024 rows. `C` has 8 rows. Those are the EnCodec ids. Nothing is added to the 1,024-way codebook.

The temporal transformer emits `h_t`. The depth transformer reads `h_t` and runs eight causal steps. Step `k` predicts codebook `k` given codebooks `0..k-1`. The output matrix is tied to the depth codebook table. Eight per-codebook biases are the only untied output parameters.

At inference the depth pass writes the companion only. A second depth pass over the user frame is a training loss, with the same weights, and is skipped on device so the phone does not spend eight extra steps inventing audio it has just encoded.

## Token representation

| Need | Representation | New codec ids |
| --- | --- | --- |
| Eight codebooks | Depth steps 0..7 over the frozen 1,024-way ids | 0 |
| 75 frames per second | One temporal step per frame | 0 |
| Who is speaking | Two role vectors | 0 |
| Time and alignment | Shared frame index and RoPE | 0 |
| Silence and pauses | The encoder's own codes for quiet audio, plus a 2-way activity head on each stream | 0 |
| Start and end of a turn | Rising and falling activity. No boundary id | 0 |
| Interruption | A 4-way turn head: silence, backchannel, hold, take-floor. The runtime also cancels playout | 0 |
| Backchannel | Turn head equals backchannel while the user activity head stays on, and the depth model still emits companion codes | 0 |
| Language | Four conditioning vectors, switched on a frame boundary when the speaker code-mixes | 0 |
| Text | Optional training head only. Stripped before packaging. No text table ships | 0 |

Codebooks are predicted coarse to fine, not as eight independent softmaxes and not as one joint `1024^8` class. A joint class is not a parameter table that fits anywhere. Independent heads ignore the residual order inside EnCodec. Groups of two codebooks per depth step would cut depth steps from 8 to 4. That remains a later compute fallback. It does not change the ids.

Vocabulary that ships: 1,024 acoustic ids, 8 codebook offsets, 2 roles, 4 language ids, and the three small heads (`2 + 2 + 4` logits). Output-head cost at the recommended width is the tied depth table, 262,144 parameters, plus 8,192 biases. The arithmetic is in `docs/MD005_PARAMETER_BUDGET.md`.

## Other shapes that were scored

### A. Joint autoregressive duplex transformer, flattened

Both streams and all eight codebooks become one token sequence. That is 1,200 tokens per second when both streams are expanded, or 150 if each frame is one token but the two streams alternate.

Simultaneous activity is two ids at the same timestamp only if the schedule keeps them. A flattened stream can drop the companion token while the user token is being read. Interruption is "stop sampling", which is easy to say and late if the model must finish the user's eight codes first. Alignment is the position in a mixed sequence, so a missing token shifts every later frame. Incremental generation is one token per step. At the recommended width, linear work of about 24 million multiply-accumulates per step times 1,200 steps is about 2.9e10 multiply-accumulates per second, before attention. The joint-frame design below is about 2.77e9 per second. The flattened clock is the risk, not the duplex idea.

### B. Alternating streams

User frame, then companion frame, as two temporal steps. Simultaneous audio is reconstructable after the pair is assembled, with a built-in wait of one step. At 75 Hz that wait is 13.333 ms if each step is a whole frame, and it is eight user codes first if the codebooks are also alternated. Interruptions wait out the user half of the schedule. Timestamps need an extra phase bit so the pair can be put back on one frame index. Incremental generation cannot emit companion audio until the user half has been consumed. Compute is about twice the joint-frame temporal cost, plus the scheduling delay. The risk is that the delay is structural. A later optimizer cannot remove it without changing the schedule.

### C. Shared trunk, two output heads, no depth order

One `h_t` and two independent 8-by-1,024 heads. Both streams are present in the sum, so overlap is representable. Interruption is a threshold on the user head. Alignment is the frame index. Generation is one shot per frame, which is cheap. The risk is the residual order: codebook 7 does not see codebook 0's choice. A second risk is that one trunk trained with a dominant user loss can ignore the companion head. Role vectors and a companion loss on every frame are required, and they are still weaker than a coarse-to-fine depth pass. This shape is kept only for the activity and turn heads.

### D. Explicit state without a joint frame

A user cache, a companion cache, and a mixer. Incremental generation and interruption (drop the companion cache, keep the user cache) are clear. Alignment has to be enforced by the mixer or the two caches drift. Two full caches cost twice the KV memory and two temporal passes per frame. The recommended model keeps one joint cache, which is the duplex state, and drops only unplayed companion samples on an interruption. It does not keep two full transformers.

## Risks in the recommended shape

- The temporal model sees each stream as a sum of eight embeddings. Codebook offsets make that sum depend on which book fired. Fine phonetic detail can still be blurred before the depth pass. A one-layer mixer over the eight user ids would fit in the unused budget. It is not in the current count.
- 75 temporal steps per second plus eight depth steps is a calculated load, not a phone measurement.
- Overlap, interruption, and backchannels are states the network can carry. No training set in the project teaches them. FLEURS is read speech.
- The frozen codec still does not emit a partial final hop. The dialogue model cannot repair that.
- Commercial clearance of the EnCodec checkpoint remains the MD-004E finding. This architecture does not change it.
