# MD-004B stateful streaming design

Installed package: `encodec` 0.1.1. Checkpoint `encodec_24khz-d7cc33bc.th`, loaded by `EncodecModel.encodec_model_24khz()`. Official files were not edited. No training.

The 24 kHz constructor sets `causal=True`, `norm='weight_norm'`, `normalize=False`, and `segment=None`. Sample rate 24 kHz. Target bandwidths are 1.5, 3, 6, 12, and 24 kbps. This study uses 6 kbps. The 48 kHz model is non-causal and was not used.

## Convolutions

`SEANetEncoder` and `SEANetDecoder` are both built with `causal=True`. Every `SConv1d` inspected on the loaded model has `causal=True`, dilation 1, and `pad_mode='reflect'`.

Encoder ratios are `[8, 5, 4, 2]`, applied in reverse, so the strides are 2, 4, 5, and 8. The product is the hop: 320 samples, 13.333 ms, 75 Hz.

`SConv1d.forward` left-pads by `(kernel - 1) * dilation - (stride - 1)`. It may also append zeros so the last window is full. Those zeros are after the real samples. They are not a read of future audio when the buffer is longer than the receptive field.

`SConvTranspose1d` uses `trim_right_ratio=1.0`. Upsampling kernels are `2 * stride`, so each new frame overlaps one previous frame. That overlap is past context.

Convolutional past field, walked in encoder order:

| Step | Kernel | Stride | Field after the step (samples) |
| --- | --- | --- | --- |
| Input convolution | 7 | 1 | 7 |
| Residual | 3 | 1 | 9 |
| Downsample | 4 | 2 | 12 |
| Residual | 3 | 1 | 16 |
| Downsample | 8 | 4 | 30 |
| Residual | 3 | 1 | 46 |
| Downsample | 10 | 5 | 118 |
| Residual | 3 | 1 | 198 |
| Downsample | 16 | 8 | 798 |
| Final convolution | 7 | 1 | 2718 |

2718 samples is 113.25 ms of past audio. Residual shortcuts are 1×1 and do not extend the field.

## Where the first frames look ahead

The convolutions are causal, but the final encoder convolution's reflect pad is not. Padding width is 6 latent frames. Reflect copies frames 1 through 6 into the left context of frame 0. An impulse at sample 2080 still moves encoder frame 0. An impulse at sample 2240 does not. The first output that matches the offline prefix therefore needs 2240 samples (93.33 ms, 7 hops).

After that fill, an impulse affects only the current and later frames. Steady-state future lookahead is 0 samples. The 93.33 ms figure is the initial fill, not a delay added to every later hop.

## LSTM

The encoder and the decoder each contain one `SLSTM`: `nn.LSTM`, 2 layers, unidirectional. `bidirectional` is left at its default, false.

`SLSTM.forward` runs `y, _ = self.lstm(x)` and drops the hidden state. The LSTM's past context is the whole utterance. A finite convolution cache does not reproduce it. The adapter stores `(h, c)` on the session and passes it on the next hop.

## Quantizer

`ResidualVectorQuantizer.encode` picks a nearest code per residual stage, independently at each frame. There is no temporal convolution, no buffer, and no lookahead. At 6 kbps and 75 Hz the model uses 8 codebooks of 1024.

## What the installed API does not provide

`encodec` 0.1.1 contains no `streaming` symbol and no cache argument on `encode` or `decode`. The codec forward does not use `LMModel`. `get_lm_model` downloads a separate checkpoint and was not called.

Missing chunk state is an API limit of this package: `SLSTM` discards its state, and each `SConv1d` call rebuilds its left pad. The network itself can keep that state. The reflect pad is a separate, real lookahead at the start of a stream. Carrying caches does not remove it. The caller has to supply those 2240 samples before the first sample is valid.

Independent hops are not this adapter. Each hop would rebuild the reflect pad and zero the LSTM. That is the MD-004 difference of about 0.070.

## Adapter

`microduplex/encodec_stream.py` wraps one loaded model.

- Convolution tails and LSTM states sit on the session, not in the package.
- With no session active, the official forward is unchanged.
- `push` accepts any chunk length. Samples accumulate until 2240 are present, then leave in multiples of 320.
- A 20 ms chunk is 480 samples, which is 1.5 hops. The extra 160 samples wait for the next chunk. They are not emitted twice and not dropped.
- `flush` emits any complete hop still buffered. It does not append zeros. A 200-sample tail filled with zeros differed from the official tail by a maximum absolute error of 0.37.
- `reset` clears that session. A second session has its own caches. The model weights are not reloaded between hops.
- On hop-aligned audio the streamed waveform matches the offline waveform to about 1e-6. The benchmark file records the validation-set figure.

## Delay, stated separately

| Quantity | Value |
| --- | --- |
| Algorithmic lookahead | 2240 samples, 93.33 ms, once, before the first sample |
| Steady-state future samples | 0 |
| Codec hop | 320 samples, 13.33 ms |
| Buffering delay | the caller's chunk: 20, 40, 80, 160, or 320 ms |
| Extra hold | less than one hop while a partial hop is unfinished |

A 20 ms caller first receives audio after 2400 samples (100 ms), because 1920 is still short of the 2240-sample fill and the next 480-sample chunk crosses it. The extra 6.67 ms is the chunk grid, not a larger lookahead.
