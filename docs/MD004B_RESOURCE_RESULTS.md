# MD-004B resource results

Desktop CPU only. The interpreter is CPython 3.12.13, x86_64, under Rosetta, torch 2.2.2. NNPACK did not initialize. None of these figures is an Android or iOS budget.

## Weights

The downloadable codec file is one checkpoint.

| Piece | Bytes |
| --- | ---: |
| Checkpoint file `encodec_24khz-d7cc33bc.th` | 93,171,529 |
| Tensors in the loaded state dict | 93,092,872 |
| Encoder parameters (7,425,792 values) | 29,703,168 |
| Decoder parameters (7,426,018 values) | 29,704,072 |
| Quantizer parameters | 0 |
| Quantizer buffers (codebooks) | 33,685,632 |

The codebooks are buffers, so a parameter count of zero does not mean the quantizer is empty. Encoder, decoder, and quantizer are the same file, not three downloads. Pickle overhead is 78,657 bytes.

Neural-package limit: 200,000,000 bytes. This checkpoint uses 93,171,529. Remaining for every other neural asset, including the dialogue model: 106,828,471 bytes. Torch, NumPy, and the `encodec` package are runtime dependencies and are not counted in that remainder.

A per-tensor int8 copy of the floating weights was written to `reports/md004b/encodec_24khz.int8.pt` (23,423,574 bytes). It was not decoded. There is no int8 inference runtime here. The copy is not evidence that 6 kbps quality survives int8.

## Time and memory

Model load from the local cache: 0.203 s.

Offline forward, 624 s of audio: wall 125.6 s, RTF 0.201.

Process peak RSS after load, and still after the encoder and the combined forward: 969,388,032 bytes. The high-water mark did not move, so this number is the desktop process, not a separate encoder activation and decoder activation. Weight bytes above are the split that was actually measured.

Streaming codec RTF is in `MD004B_STREAMING_RESULTS.md`. The measurement loop also recorded process CPU time at about 7.8 times wall time. That ratio includes STOI and torch's default threads. It is not a claim that the codec needs eight cores, and it is not a phone trace.

## What this does not show

A streaming codec that fits under 200 MB on a laptop CPU is not a full-duplex conversational model, and it is not a mobile runtime. The dialogue model has not been trained. Its weights still have to fit in the 106,828,471 bytes left.
