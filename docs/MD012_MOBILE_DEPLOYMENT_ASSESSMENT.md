# MD-012 mobile deployment assessment

No Android device and no iPhone were available. Every mobile figure below is pending. The Mac timings are not a device result.

## Android

Pending: native ARM64 runtime on a mid-range phone, load time, sustained p50 and p99 with the codec in the hop, memory, thermal rise, battery over 30 minutes, and audio-callback behavior when a call interrupts playback. The Mac result that matters for that plan is the 4-thread schedule. Eight PyTorch threads on this laptop produced the long hops. A phone test should fix the thread count in the native runtime and record it, rather than assume 8 threads.

ONNX Runtime is not installed in this environment, so an Android execution path was not built.

## iOS

Pending: the same sustained-latency, memory, thermal, and battery list, plus whether the shape can run in the native audio callback without building a queue. coremltools is not installed. A linear layer traced with TorchScript. The stateful eight-step loop was not exported, and a Neural Engine time was not measured.

Candidate C's Mac RSS during the timed cells stayed under about 500 MB. That is a laptop process figure with the model already resident. It is not a phone budget.

Offline operation was true for these CPU runs: the codec and the dialogue step loaded from local files. That does not certify a store build.
