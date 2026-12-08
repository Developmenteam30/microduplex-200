# Runtime research

No runtime is selected. The student architecture and export format do not exist yet, so choosing Kotlin, LiteRT, ONNX Runtime, Core ML, or MLX now would be a guess. The notes below are capability questions, not a bake-off.

## Android

| Path | What it would have to prove |
| --- | --- |
| Native Kotlin plus a C or C++ engine | Can host the audio device and the model, but the engine still needs streaming kernels. |
| LiteRT | Needs the student's operators, including causal attention and streaming convolution, in a mobile build. Unknown for this model. |
| ONNX Runtime Mobile | Same operator question, plus int8 or int4 execution providers. Unknown. |
| Custom native runtime | Closest in spirit to Kyutai's Rust server. That server is a teacher runtime, not an Android student, and its Metal or CUDA builds were not ported here. |

## iOS

| Path | What it would have to prove |
| --- | --- |
| Swift | Host application only. Not a model runtime. |
| Core ML | Streaming state, causal masks, and quantised weights need an export path that has not been shown for Moshi or Human-1. |
| MLX | Moshi ships an MLX stack and describes it for iPhone and Mac. The FAQ still says the current model does not run on an M1. A future student could use MLX only after its own export fits the phone. |
| Metal | The Rust Moshi server has a Metal feature. That is a teacher-server fact, not a student-runtime decision. |

## Questions carried forward

`research/mobile_runtime/options.py` lists the open items: streaming operators, causal attention, audio buffering, concurrent input and output, quantised inference, and resident memory.

Concurrent input and output is a product requirement and a runtime requirement. A runtime that captures the microphone only after the speaker queue drains is sequential, even if the network file is a Moshi checkpoint.

Buffering has a documented teacher failure mode: MLX and Rust Moshi keep a fixed cache and stop around five minutes. A thirty-minute mobile session needs a cache policy the teacher runtimes, as documented, do not have. Copying that cache into the student would fail the stability target.

No React Native application is part of this phase.
