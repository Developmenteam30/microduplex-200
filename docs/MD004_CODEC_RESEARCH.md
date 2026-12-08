# MD-004 codec research

Four published codecs were inspected from their own repositories, model cards, and configuration files. No custom codec was trained. C3, C3-D, the FSQ step-300 checkpoint, and the FSQ-D3 checkpoint were hashed and left unchanged.

A fact below is marked as code or file evidence. A number that was not measured on this machine is marked as a published figure or an untested size.

## EnCodec 24 kHz

Source: [facebookresearch/encodec](https://github.com/facebookresearch/encodec), release `encodec` 0.1.1, checkpoint `encodec_24khz-d7cc33bc.th`. The repository `LICENSE` is the MIT licence and covers the code. The Hugging Face card for `facebook/encodec_24khz` returned no `license` field from the model API. Training-data restrictions were not established.

`EncodecModel.encodec_model_24khz()` builds the encoder and decoder with `causal=True`. In `encodec/modules/conv.py`, a causal `SConv1d` left-pads by the kernel and may append zeros so the last window is full. Those zeros are not future audio. The SEANet encoder and decoder each add an `SLSTM`. `nn.LSTM` is constructed without `bidirectional=True`, so it reads the sequence in order. Its forward method discards the hidden state.

The Hugging Face config lists `use_causal_conv: true`, `sampling_rate: 24000`, and `upsampling_ratios: [8, 5, 4, 2]`. The product is 320 samples, 13.33 ms, and the loaded model reports 75 Hz. Bandwidths in the loader are 1.5, 3, 6, 12, and 24 kbps, using 2, 4, 8, 16, and 32 codebooks of 1,024. The 48 kHz checkpoint is a different, non-causal model and was not used.

The file executed here is 93,171,529 bytes. The loaded module has 14,851,810 parameters. A separate Hugging Face `model.safetensors` is 93,119,608 bytes and the model API reports 23,273,218 parameters. That safetensors file was not the file executed. Installed `encodec/model.py` has no streaming-cache method. `segment` is `None` for the 24 kHz model, so `encode()` runs the whole tensor.

## Descript Audio Codec, 24 kHz

Source: [descriptinc/descript-audio-codec](https://github.com/descriptinc/descript-audio-codec). The README says the code and the released weights are MIT. Release 0.0.4 asset `weights_24khz.pth` is 299,001,381 bytes at 8 kbps. The 16 kHz and 44.1 kHz releases are separate files.

`dac/model/dac.py` builds the encoder with `WNConv1d(..., kernel_size=7, padding=3)` and the decoder with the same padding on its outer convolutions. Padding 3 on a kernel of 7 reads past and future samples. Residual units compute `padding = ((kernel - 1) * dilation) // 2`, which is also symmetric. Chunked compression in the README is a memory path for long files. It is not a causal stream.

The package did not run here. `descript-audio-codec==1.0.0` depends on `descript-audiotools==0.7.2`, which depends on `librosa==0.11.0`, `numba==0.68.1`, and `llvmlite==0.50.0`. The llvmlite build stopped because `cmake` is not installed. The DAC classes were not reimplemented.

## SNAC 24 kHz

Source: [hubertsiuzdak/snac](https://github.com/hubertsiuzdak/snac) and the `hubertsiuzdak/snac_24khz` card. The repository licence is MIT. The card YAML says `license: mit`. The card states 0.98 kbps, 24 kHz, 19.8 million parameters, and token rates of about 12, 23, and 47 Hz.

The checked-in config is `encoder_rates: [2, 4, 8, 8]`, `vq_strides: [4, 2, 1]`, `codebook_size: 4096`, `attn_window_size: null`, and `noise: true`. The hop is 512 samples. `snac/layers.py` uses `padding=3` on the kernel-7 convolutions and the same centered residual padding as DAC. The speech checkpoint omits local attention. It does not become causal by omitting attention. `NoiseBlock` adds Gaussian noise during decode, so two decodes of the same codes differ unless the seed is fixed. There is no streaming method. The executed weight file is 79,488,254 bytes. The loaded module has 19,842,914 parameters.

## Mimi

Source: [kyutai/mimi](https://huggingface.co/kyutai/mimi) and the Mimi section of [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi). The model card licence is CC-BY-4.0. The Moshi README says the weights are CC-BY-4.0. Kyutai describes Mimi as fully streaming, 24 kHz to 12.5 Hz, 1.1 kbps, with 80 ms frame latency.

The published config has `use_causal_conv: true`, `sampling_rate: 24000`, `frame_rate: 12.5`, `upsampling_ratios: [8, 6, 5, 4]`, `codebook_size: 2048`, `trim_right_ratio: 1.0`, and `sliding_window: 250`. The ratio product is 960 samples. With `compress: 2`, the frame hop is 1,920 samples, which is 80 ms. The config JSON does not contain `num_quantizers`. Transformers 4.46.3 therefore fills its default of 32. Eight codebooks at 11 bits and 12.5 Hz is 1.1 kbps, which is the rate Kyutai states. The scored run used 8. Quality at all 32 was not measured.

`MimiConv1d.forward` in transformers 4.46 left-pads each call and takes no padding cache. `encode()` accepts `encoder_past_key_values` for the transformer cache only. The executed `model.safetensors` is 384,649,828 bytes. The safetensors metadata lists 96,151,393 parameters. The loaded module reports 79,308,609 parameters. Both counts are recorded because they do not match. No standalone int8 Mimi file is in that repository tree.

## What was not taken further

NanoCodec and FocalCodec-Stream were already sized in MD-002 above the 200 MB file budget, and NanoCodec's own card says its encoder is not causal. They were not added as a fifth or sixth candidate.
