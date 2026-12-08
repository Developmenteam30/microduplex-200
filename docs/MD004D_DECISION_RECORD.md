# MD-004D decision record

EnCodec 24 kHz at 6 kbps is not ready for selection and is not frozen.

| Question | Result |
| --- | --- |
| Engineering correctness | Not closed. Emitted hops match offline. `flush` does not return a partial hop or any input shorter than 2,240 samples. The official equal-length tail was not reconstructed from streaming state. |
| Desktop performance | From MD-004C, unchanged adapter: 40 ms is the smallest real-time chunk on this M1. 20 ms is not. Long sessions here ran at about 0.52–0.58 RTF in 80 ms chunks. |
| Human intelligibility | BLOCKED. Listener count 0. |
| Mobile feasibility | NOT TESTED. No handset was run. |
| Commercial licensing | Not cleared. The 0.1.1 licence in use is CC BY-NC 4.0. |
| Package feasibility | Neural checkpoint 93,171,529 bytes. Remainder 106,828,471. Desktop runtimes are a separate 700,448,768 bytes and are not the app download. |

The adapter hash was the same before and after: `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953`. No training was run. Half-hour streaming kept length, stayed finite, and did not leak across resets or interleaved sessions. That does not make the codec selected.

No Hinglish claim, no mobile claim, and no full-duplex claim follows from these tests. The dialogue model was not trained.
