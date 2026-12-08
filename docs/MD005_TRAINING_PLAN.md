# MD-005 training plan

This is a plan. No stage was run. No checkpoint was written. No dataset was downloaded. Participant consent is still the MD-003A5 hold: zero recordings, zero usable minutes, recruitment not allowed.

Commercial clearance is not assumed for FLEURS, for any conversational corpus, or for a distillation teacher.

## What FLEURS can and cannot do

The accepted FLEURS material is read speech, one speaker, Hindi and English sentences. A single-stream codec-token loss can be defined on it: encode with the frozen model, predict the eight codebooks, decode, and compare. That loss teaches the depth stack to read this codec. It does not teach overlap, interruption, backchannels, turn-taking, or Hinglish. There is no Hinglish split.

Even that warmup waits on a training approval. The project hold blocks MD-003B training. This milestone does not lift the hold.

## Stages, in order, none started

1. **Acoustic token fit, one stream.** Frozen encoder, depth loss on Hindi and English read frames, temporal model seeing only that one stream plus silence on the other. Purpose: the 1,024-way head matches this checkpoint. Pass is a desktop reconstruction check, not a duplex claim.
2. **Joint two-stream loss.** Both streams at every frame, including frames where one side is quiet. The user-side depth pass is the listening loss. The companion-side pass is the generation loss. Requires synchronized two-channel audio with a shared clock. FLEURS does not supply it.
3. **Overlap, interruption, yield, backchannel.** Frame labels for those four events, trained only where a manifest marks them. The companion stream is trained to keep emitting on a backchannel label and to yield on an interruption label. Unlabeled mixture of two FLEURS clips is not a substitute: it has no conversational timing and no consent to build mixtures for this purpose.
4. **Language conditioning.** Hindi, English, and Hinglish ids on real code-mixed speech. Hinglish is not in the accepted manifests. MD-003A6 found no Hinglish candidate that cleared review.
5. **Distillation.** A full-duplex teacher can provide frame-aligned codes or hidden targets if its licence and its training-data terms allow a commercial student. MD-002 left those terms open. No teacher is fetched here. Distillation does not replace stage 3 if the teacher never saw Hindi or Hinglish overlap.
6. **Int8.** Post-training symmetric quantization first, because the package math assumes it. Quantization-aware training only if that pass misses the listening gates. The frozen EnCodec file stays fp32. A quantized codec would be a new asset and a new decision.

## Minimum data before stage 2

| Requirement | Evidence in the project |
| --- | --- |
| Two channels, shared 24 kHz clock, speaker A the user and speaker B the companion | Not in FLEURS. IndicVoices conversational audio, as reviewed in MD-003A6, is 8 kHz telephone and had no overlap labels in the sections reviewed. It was not downloaded. |
| Overlap intervals, interruption points, backchannel intervals | Defined as labels in MD-002. No accepted manifest rows. |
| Hindi, English, and Hinglish conversational minutes with consent | MD-003A3 records 0 / 0 / 0 minutes. Consent text is still a draft. |
| Rights to train a shipped model and to redistribute weights | Not established. FLEURS CC-BY does not cover FLORES text, and it does not create duplex labels. |

Stage 1 can be specified on data the project already accepted. Stages 2 through 4 cannot. Inventing a corpus, assuming consent, or treating a restricted download as available would not fill this table.

## Optimization sketch, for when a stage is actually approved

Codec parameters stay frozen. Loss is the sum of the eight codebook cross-entropies, weighted toward the coarse books, plus the activity and turn-mode heads. Teacher forcing uses the true previous companion frame. A scheduled sampling portion can start only after stage 2 exists. No learning rate, batch size, or step count is chosen here, because no run is authorized.
