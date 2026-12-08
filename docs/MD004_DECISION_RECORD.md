# MD-004 decision record

No candidate is selected. The production package is not frozen, and no fine-tune was started.

The selection order was intelligibility, causal streaming, stable chunks, mobile CPU, a complete package under 200 MB, a commercial licence, and a path to Hinglish. A missing listening score stops the first item for every row. Hinglish audio was not in this validation set.

| Requirement | EnCodec 24 kHz | DAC 24 kHz | SNAC 24 kHz | Mimi |
| --- | --- | --- | --- | --- |
| Intelligible Hindi and English | Objective correlation is 0.93 at 6 kbps and 0.97 at 24 kbps. No listener score. | Not measured. | Objective correlation is about 0.67 to 0.69. No listener score. | Objective correlation is about 0.78 to 0.82 at 8 codebooks. No listener score. |
| Causal encoder and decoder | Yes, in the 0.1.1 source. | No. Padding is centered. | No. Padding is centered. | Yes, in the published config and conv code. |
| Chunk reconstruction matches offline | No. Max abs difference 0.070. The API keeps no cache. | Not run. | No. Max abs difference 0.123. | No. Max abs difference 0.041. Transformers 4.46 keeps no convolution cache. |
| Mobile CPU | Not measured. Desktop RTF is 0.16. | Not measured. | Not measured. Desktop RTF is about 0.5. | Not measured. Desktop RTF is 0.22. |
| Official codec file under 200 MB | Yes, 93,171,529 bytes, before a dialogue model. | No, 299,001,381 bytes. | Yes, 79,488,254 bytes, before a dialogue model. | No, 384,649,828 bytes. |
| Commercial licence | Code is MIT. A separate weight card licence was not published on the HF API. | README says MIT. | MIT. | CC-BY-4.0. |
| Hinglish evidence | None in this run. | None. | None. | None. |

EnCodec is the only candidate whose official 24 kHz checkpoint is causal, under 200 MB by itself, and objectively close to the validation waveforms at both scored bandwidths. That is not a selection. The installed loader does not stream, nobody has scored the listening files, and 75 Hz with 8 or 32 codebooks is a heavier token clock than the 12.5 Hz budget used for the dialogue model. Those facts stay open.

Mimi is causal in its configuration and has the 80 ms frame the duplex design asked for. Its published weight file is larger than the entire 200 MB package. The local int8 copy was not decoded, so it is not evidence that a smaller Mimi still reconstructs.

SNAC is small and MIT, and its encoder reads future samples. DAC's 24 kHz weight file is already over 200 MB, its convolutions are centered, and it did not run.

The next valid step is a person writing listening scores for the files in `reports/md004_listening_manifest.csv`. A streaming pass would require the official cache API, not another independent-chunk call. No training run follows from this record.
