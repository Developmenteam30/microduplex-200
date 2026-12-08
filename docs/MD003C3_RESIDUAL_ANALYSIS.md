# MD-003C3 residual analysis

Residuals were measured on all 312 accepted validation clips, 4 frames each, with both checkpoints held read-only. The distance reported here is the Euclidean norm, the square root of the assignment distance.

## Original C3

| Stage | Residual L2 | Quantization error | Nearest code | Second nearest | Error / residual |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.186 | 0.136 | 0.136 | 0.181 | 0.73 |
| 1 | 0.136 | 0.122 | 0.122 | 0.130 | 0.90 |
| 2 | 0.122 | 0.097 | 0.097 | 0.109 | 0.80 |
| 3 | 0.097 | 0.083 | 0.083 | 0.089 | 0.86 |

The per-dimension residual standard deviation stays near 0.009. The mean absolute value falls from 0.012 to 0.004. The encoder output is small but not a constant: L2 varies, and the median stage-0 L2 is 0.149 against a mean of 0.186.

The first code removes a modest part of that vector. Its own norm is 0.096, against a dead-row median of 0.0064. After that subtraction, each later stage is asked to quantize a residual whose nearest and second-nearest codes are almost the same distance away. Those stages still use only 3 or 4 rows, and each leaves most of the residual in place. The later residuals are real, but the tables do not contain directions that match them. The unused rows are still the initialization cloud, whose nearest-neighbour separation on a 256-row sample is 0.0078.

## C3-D

| Stage | Residual L2 | Quantization error | Nearest code | Second nearest |
| --- | ---: | ---: | ---: | ---: |
| 0 | 11.70 | 1.53 | 1.53 | 1.91 |
| 1 | 1.53 | 1.35 | 1.35 | 1.37 |
| 2 | 1.35 | 1.28 | 1.28 | 1.32 |
| 3 | 1.28 | 1.26 | 1.26 | 1.27 |

The stage-0 residual is about 63 times larger than on C3. The median used-row norm in codebook 0 is 8.55. The dead-row median is still 0.0065. The encoder representation and the winning codes changed scale together. Stages 1–3 then see a residual of L2 about 1.3 and shave off very little. Their nearest and second-nearest distances differ by a few hundredths, so those assignments are not carrying a distinct residual component.

## Why a revived row loses the next window

A replacement was not written. One stage residual from the first Hindi training clip was compared with the incumbent code on a later Hindi training clip.

On C3 the copied vector has norm 0.131 and the incumbent has norm 0.096. The copy is closer on 3 of the 4 next frames at stage 0, and on 1 of 4 frames at each later stage. A single copied frame can win a few nearby frames. It does not win the variety of clips in a 50-step window, so its assignment count returns to zero and the recovery rule replaces it again.

On C3-D the same comparison fails for a different reason. The incumbent norm is 12.5 and the copied residual norm is 0.19. Mean distance to the incumbent is 1.53. Mean distance to the copied residual is 11.7. The copy is closer on 1 of 4 frames. A raw residual from an earlier clip is not a competitive code once the live rows and the encoder have left the original scale. Writing those raw residuals is also what put 251 codebook-0 rows above norm 0.05 and lifted the reconstruction standard deviation from 0.006 to 0.36.

The replacement frequency is high enough to keep recycling rows that just lost, and the vectors it writes are the wrong scale for the decoder that C3 had learned. The Adam reset is not the defect. An unselected row does not move whether its moment is cleared or was already zero.
