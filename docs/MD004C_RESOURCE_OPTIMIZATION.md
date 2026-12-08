# MD-004C resource optimization

The baseline adapter and its weights were not changed. Thread and mkldnn trials used the same session code. Default thread count on this machine is 8.

## Package

| Piece | Bytes |
| --- | ---: |
| Checkpoint `encodec_24khz-d7cc33bc.th` | 93,171,529 |
| Encoder parameters | 29,703,168 |
| Decoder parameters | 29,704,072 |
| Quantizer parameters | 0 |
| Quantizer buffers (codebooks) | 33,685,632 |
| State dict | 93,092,872 |

The neural package is the checkpoint, 93,171,529 bytes. Limit 200,000,000. Remaining for the dialogue model and any other neural asset: 106,828,471 bytes. Torch, NumPy, and `encodec` are runtime, not part of that remainder. The naive int8 file from MD-004B was not decoded again. Checkpoint size alone does not select the codec.

## What was tried

Four validation clips, 80 ms chunks, compared with the offline waveform.

| Setting | RTF | Correlation vs offline |
| --- | ---: | ---: |
| Baseline, 8 threads | 0.574 | 1.000 |
| 1 thread | 0.509 | 1.000 |
| 2 threads | 0.394 | 1.000 |
| 4 threads | 0.387 | 1.000 |
| 8 threads, set again | 0.523 | 1.000 |
| mkldnn off | 0.401 | 1.000 |

Sample error stayed near 1e-7. Two and four threads were faster than the default eight on this desktop, with no measured quality change. The 20/40 ms sweep was not repeated at four threads, so the realtime threshold stays 40 ms at the baseline setting.

Dynamic int8 quantization of the LSTM did not run. `quantize_dynamic` failed while copying weight-norm modules: only user-created leaf tensors support deepcopy. No quantized quality number exists.

The adapter still allocates on each push: it concatenates the pending numpy buffer, stores new convolution and LSTM state, and wraps each drained hop in a tensor. Those copies were not rewritten in this pass.

Load time was 0.207 s. Desktop process peak RSS in the latency sweep was 912,924,672 bytes.
