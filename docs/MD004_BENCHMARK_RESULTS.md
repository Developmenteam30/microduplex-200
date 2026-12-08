# MD-004 benchmark results

Validation only. First 2.0 seconds, at least 1.0 second, 24 kHz. Hindi has 204 clips and English 108. Length mismatches are 0. STOI was valid on every scored clip. Hashes of C3, C3-D, FSQ step 300, FSQ-D3, and both manifests were unchanged.

| Candidate | Language | STOI | ESTOI | SNR dB | Correlation | L1 | Spectral convergence | RMS ratio | Peak | RTF |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EnCodec 6 kbps | Hindi | 0.871 | 0.790 | 9.44 | 0.934 | 0.0093 | 0.224 | 0.984 | 0.308 | 0.163 |
| EnCodec 6 kbps | English | 0.920 | 0.854 | 8.74 | 0.916 | 0.0143 | 0.240 | 0.985 | 0.432 | 0.161 |
| EnCodec 24 kbps | Hindi | 0.937 | 0.896 | 13.49 | 0.971 | 0.0056 | 0.144 | 0.998 | 0.303 | 0.180 |
| EnCodec 24 kbps | English | 0.963 | 0.933 | 12.41 | 0.961 | 0.0090 | 0.152 | 1.004 | 0.426 | 0.180 |
| SNAC 24 kHz | Hindi | 0.759 | 0.618 | 2.20 | 0.668 | 0.0218 | 0.394 | 1.033 | 0.307 | 0.498 |
| SNAC 24 kHz | English | 0.828 | 0.684 | 3.04 | 0.690 | 0.0284 | 0.387 | 1.020 | 0.441 | 0.566 |
| Mimi, 8 codebooks | Hindi | 0.766 | 0.622 | 5.18 | 0.818 | 0.0157 | 0.325 | 0.908 | 0.263 | 0.218 |
| Mimi, 8 codebooks | English | 0.844 | 0.703 | 4.99 | 0.781 | 0.0225 | 0.337 | 0.910 | 0.356 | 0.224 |
| DAC 24 kHz |  |  |  |  |  |  |  |  |  | Not run |

These STOI values describe the 2-second validation window. They do not by themselves establish that a person understands the speech. The listening column is empty.

## Streaming

Independent chunks against one offline reconstruction:

| Candidate | Hop | Offline RTF | First chunk seconds | Max abs difference | State carried |
| --- | ---: | ---: | ---: | ---: | --- |
| EnCodec 6 kbps | 320 | 0.161 | 0.036 | 0.0702 | No |
| EnCodec 24 kbps | 320 | 0.188 | 0.033 | 0.0697 | No |
| SNAC | 512 | 0.573 | 0.207 | 0.1233 | No |
| Mimi | 1920 | 0.223 | 0.150 | 0.0409 | No |

The first-chunk time is desktop CPU time, not the algorithmic delay. EnCodec's first chunk is 13.3 ms of audio and took 36 ms of CPU. Mimi's first chunk is 80 ms of audio and took 150 ms.

## Packages

| Candidate | Official bytes | Loaded parameters | Local int8 bytes, quality not remeasured |
| --- | ---: | ---: | ---: |
| EnCodec | 93,171,529 | 14,851,810 | 23,421,542 |
| SNAC | 79,488,254 | 19,842,914 | 20,003,822 |
| Mimi | 384,649,828 | 79,308,609 loaded; safetensors metadata 96,151,393 | 96,359,994 |
| DAC 24 kHz | 299,001,381 | Not loaded | Not made |

The 200 MB limit is 200,000,000 bytes. Mimi and DAC are over that limit as codec files alone. EnCodec and SNAC are under it as codec files alone.

## DAC blocker

`uv pip install descript-audio-codec==1.0.0` failed building `llvmlite==0.50.0` because `cmake` was not found. The dependency chain is `descript-audiotools==0.7.2`, `librosa==0.11.0`, `numba==0.68.1`. No substitute encoder was run.
