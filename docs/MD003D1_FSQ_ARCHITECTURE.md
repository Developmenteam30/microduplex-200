# MD-003D1 FSQ architecture

This codec is a new experiment. It does not load or modify the C3 or C3-D checkpoints. The quantizer is finite scalar quantization. It does not use the residual vector-quantizer embedding tables.

Audio stays at 24 kHz mono, the same rate as the accepted FLEURS conversions. The encoder is a causal stack: a kernel-7 convolution, then four stages. Each stage has two residual units (dilations 1 and 3) and a strided causal convolution. The strides are 4, 5, 6, and 4. Their product is 480 samples, so each frame is 20 ms and the frame rate is 50 Hz. The channel width starts at 32 and doubles until 256. A final causal convolution projects the frame to 16 channels.

Finite scalar quantization bounds each channel with `tanh`, scales it by `(levels - 1) / 2`, and rounds to an integer. The rounding gradient is a straight-through estimator. Levels are odd, so each integer maps back to the same bin: one channel has 7 levels and the other fifteen have 5. There is no embedding table and no quantizer parameter. The decoder reads those bins directly. Bits per frame are 37.64. That is 800 scalar values per second, not a learned codebook index.

The decoder mirrors the encoder with nearest-neighbour upsampling and causal convolutions. Its output passes through `tanh`, so the waveform stays in [-1, 1]. The receptive field is 3230 samples, 134.6 ms of past audio. There is no lookahead. Steady-state algorithmic latency is one frame, 20 ms. A streaming call encodes one hop at a time from a cache of the receptive field, then decodes the codes produced so far and keeps the new hop.

The network has 3,454,609 parameters. The quantizer contributes zero. Causal convolutions and residual units are the same left-padded layers used by the earlier codec. The collapsed codebook quantizer is not instantiated.

The reconstruction objective is waveform L1 plus multi-resolution log-magnitude L1 and spectral convergence at FFT sizes 512, 1024, and 2048. Frames whose reference energy is below 1e-4 are left out of spectral convergence, and the remaining denominator is floored at 1e-2. FSQ has no codebook or commitment term, so the quantization loss is logged as zero. No teacher model is used.
