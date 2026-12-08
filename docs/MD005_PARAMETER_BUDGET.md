# MD-005 parameter budget

No weights were created. Counts are exact products of the shapes below. Int8 size starts at one byte per parameter and then adds the allowances in the last section. The codec checkpoint is included in every package total. Runtime libraries are not.

| Cap | Bytes |
| --- | ---: |
| Neural package limit | 200,000,000 |
| Frozen EnCodec checkpoint | 93,171,529 |
| Dialogue and other neural assets | 106,828,471 |

## Formula

Temporal layer, grouped-query attention, SwiGLU:

`2 * d * d + 2 * d * kv_dim + 3 * d * ff + 2 * d`

`kv_dim = kv_heads * (d / heads)`. The last `2 * d` is two RMSNorm scales. Rotary positions add no parameters.

Depth layer uses the same formula at the depth width. The depth output matrix is tied to the depth codebook table, so it is not added again. Eight biases of 1,024 are added once.

Shared tables:

| Table | Shape |
| --- | --- |
| Temporal acoustic ids | 1,024 by `d` |
| Temporal codebook offsets | 8 by `d` |
| Roles | 2 by `d` |
| Language | 4 by `d` |
| Depth projection | `d` by `d_depth` |
| Depth acoustic ids | 1,024 by `d_depth` |
| Depth step ids | 8 by `d_depth` |
| Label heads | `d` by 2, `d` by 2, and `d` by 4 |

## Three configurations

| | Floor `d0` | Recommended `d1` | High `d2` |
| --- | ---: | ---: | ---: |
| Temporal layers | 6 | 8 | 12 |
| Hidden size | 384 | 512 | 640 |
| Heads | 6 | 8 | 8 |
| KV heads | 2 | 4 | 4 |
| Head dimension | 64 | 64 | 80 |
| KV width | 128 | 256 | 320 |
| Feed-forward width | 1,024 | 1,408 | 1,792 |
| Depth layers | 2 | 2 | 4 |
| Depth width | 192 | 256 | 320 |
| Depth heads / KV heads | 4 / 2 | 4 / 2 | 4 / 2 |
| Depth feed-forward | 512 | 768 | 896 |
| Temporal stack | 9,441,792 | 23,601,152 | 56,048,640 |
| Temporal acoustic table | 393,216 | 524,288 | 655,360 |
| Depth stack | 811,776 | 1,573,888 | 4,672,000 |
| Depth acoustic table | 196,608 | 262,144 | 327,680 |
| Depth input projection | 73,728 | 131,072 | 204,800 |
| Roles, language, offsets, heads, norms, biases | 18,752 | 22,272 | 25,792 |
| **Parameters** | **10,935,872** | **26,114,816** | **61,934,272** |

Label-head and bias rows are inside the last line. Untying the depth output would add another `1,024 * d_depth` parameters: 196,608, 262,144, or 327,680. A 16,384-word text table at the temporal width would add 6,291,456, 8,388,608, or 10,485,760 parameters and is not in the package.

## Bytes

Symmetric int8: one byte per parameter, one fp16 scale per output row, no zero point. Metadata allowance is 65,536 bytes. A further 262,144 bytes is reserved for the quantizer file header and any small frozen table that is not a parameter. Affine int8 would add one zero-point byte per scaled row: 26,590, 46,366, or 88,414 bytes. Those zero points are not in the totals.

| | Floor | Recommended | High |
| --- | ---: | ---: | ---: |
| Int8 parameters | 10,935,872 | 26,114,816 | 61,934,272 |
| fp16 scales | 53,180 | 92,732 | 176,828 |
| Metadata | 65,536 | 65,536 | 65,536 |
| Reserve | 262,144 | 262,144 | 262,144 |
| Dialogue neural bytes | 11,316,732 | 26,535,228 | 62,438,780 |
| EnCodec checkpoint | 93,171,529 | 93,171,529 | 93,171,529 |
| **Package** | **104,488,261** | **119,706,757** | **155,610,309** |
| Under 200,000,000 | 95,511,739 | 80,293,243 | 44,389,691 |

No configuration uses the whole 106,828,471-byte dialogue allowance.

## Why `d1` is the one to build

`d1` is large enough for a coarse-to-fine depth pass and an eight-layer temporal model, and small enough that a later fp16 copy of those same 26,114,816 weights is 52,229,632 bytes. With the checkpoint that is 145,401,161 bytes, still under the limit, before scales. The high configuration as fp16 is 123,868,544 plus 93,171,529 = 217,040,073 bytes, which misses the limit. The floor configuration is the compute spare if a phone cannot finish `d1` inside a frame. It is not the default: six layers at width 384 is a weak model for three language conditions and two streams.

The unused 80,293,243 bytes stay unused on purpose. They are room for a fp16 fallback, a user-code mixer, or scale growth. They are not a second codec and not a text vocabulary.
