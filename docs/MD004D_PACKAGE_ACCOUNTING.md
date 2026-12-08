# MD-004D package accounting

The neural asset is one checkpoint, `encodec_24khz-d7cc33bc.th`, 93,171,529 bytes. Encoder parameters, decoder parameters, and quantizer buffers are inside that file. They are not extra downloads.

| Piece | Bytes |
| --- | ---: |
| Checkpoint file | 93,171,529 |
| State dict tensors | 93,092,872 |
| Encoder parameters | 29,703,168 |
| Decoder parameters | 29,704,072 |
| Quantizer parameters | 0 |
| Quantizer buffers | 33,685,632 |

Neural limit: 200,000,000 bytes. Remainder for the dialogue model and any other neural file: 106,828,471 bytes. The checkpoint is under the limit. That does not select the codec.

## Runtime, not neural weights

Installed desktop directories, measured with `du`:

| Directory | Bytes |
| --- | ---: |
| torch | 585,318,400 |
| numpy | 105,304,064 |
| torchaudio | 9,502,720 |
| encodec | 323,584 |
| Total | 700,448,768 |

These are not added to the 200 MB neural budget, and they are not an application download size. No phone package was built. `application_download_bytes` is unknown.

## Licence on the code that was run

The installed `encodec` 0.1.1 licence file, and the `v0.1.1` tag on GitHub, are Creative Commons Attribution-NonCommercial 4.0. The current `main` branch licence is MIT. The MIT text was not treated as covering the 0.1.1 checkpoint. Training-data terms were not established. Commercial use is not cleared.
