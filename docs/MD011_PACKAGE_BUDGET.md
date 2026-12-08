# MD-011 package budget

The neural package is the EnCodec checkpoint plus the dialogue weights, plus a quantization file when one exists. Runtime libraries are outside that sum. ONNX Runtime and coremltools are not installed here, so their install size was not measured. PyTorch itself is the runtime used for these timings and is not counted as a neural asset.

Limit: 200,000,000 bytes. Totals are integer byte sums.

| Asset | Bytes | Remaining |
| --- | ---: | ---: |
| EnCodec checkpoint alone | 93,171,529 | 106,828,471 |
| d1 FP32 weights plus codec | 197,630,793 | 2,369,207 |
| B FP32 weights plus codec | 127,737,161 | 72,262,839 |
| C FP32 weights plus codec | 109,102,409 | 90,897,591 |
| d1 dynamic int8 state plus codec | 122,018,927 | 77,981,073 |

The int8 figure is the byte size of a state file written in a temporary directory and then deleted. It is not a retained checkpoint and it was slower at runtime than FP32. FP16 package numbers in the architecture note are half the FP32 weight bytes plus the codec. No FP16 file was produced, because the half-precision step did not run.

d1 FP32 still fits, with 2,369,207 bytes to spare. That margin is too small for another neural file beside the current dialogue weights. B and C leave more room because they have fewer parameters. Nothing in this milestone splits the download.
