# MD-003C3 RVQ failure analysis

Both checkpoints were read and not written. No optimizer step and no codebook replacement were performed.

| Checkpoint | SHA-256 |
| --- | --- |
| `checkpoints/md003b3/c3/best.pt` | `cb18c98739d666cb61f0078800b5932740b65e87a67b084939f0bbd4d65fd497` |
| `checkpoints/md003c2/c3d/best.pt` | `47fd9a5cc4a650a1f3ed66c694c59fcdb76922a0343e47f96b6f78762a70750a` |

The script is `scripts/diagnose_rvq_collapse.py`. It scores every accepted validation clip for 4 frames (7680 samples) and four training clips for gradients. Numbers below come from `reports/md003c3_rvq_diagnostics.json`, `reports/md003c3_residual_diagnostics.json`, and `reports/md003c3_gradient_diagnostics.json`.

## Implementation

The quantizer is residual vector quantization over four `nn.Embedding` tables. Each table is 1024 by 128. The encoder emits `[batch, 128, frames]`. Initialization is uniform on ±1/1024. There is no EMA.

At each stage the distance is squared Euclidean, `||x||^2 - 2 x·w + ||w||^2`, and the assignment is `argmin`. The chosen row is added into the quantized vector and subtracted from the residual. The value passed to the decoder is `latent + (quantized - latent).detach()`, so the forward value is the sum of the chosen rows and the quantized tensor itself receives no gradient.

The codebook loss is `mse(chosen, residual.detach())`. It updates only the selected rows. The commitment loss is `0.25 * mse(residual, chosen.detach())`. It updates the encoder path and not the embedding. Training uses Adam at 1e-4 with betas (0.9, 0.999), no weight decay, float32, no mixed precision, and no gradient clipping.

## What the assignments do

On the original C3, codebook 0 uses 1 of 1024 entries for 100% of 1248 validation tokens. Perplexity is 1. The other books use 3, 4, and 4 entries. The most-used share is 100%, 50%, 25%, and 50%.

C3-D uses 4, 6, 7, and 6 entries on this 4-frame pass. Perplexity stays about 4. The most-used share is 25%, 26%, 50%, and 25%. The earlier 16-frame pass found 5, 8, 10, and 8 entries. Both passes leave more than 99% of each book unused.

The saved C3 Adam moments are nonzero on 7, 11, 21, and 29 rows. The other rows have a zero moment, which means they never received an assignment during that training run. C3-D was saved without optimizer state.

## Ranked causes

1. Embedding gradients exist only for the winning rows. On every probed batch, reconstruction loss and commitment loss put a gradient on zero codebook rows. Codebook loss puts a gradient on 1 row in C3 codebook 0 and on 3 or 4 rows in the later books. C3-D codebook 0 receives 4 rows. The encoder gradient from the codebook loss is 0. Unused rows cannot move, so the first row that moves stays the nearest neighbour.

2. The live row and the dead rows sit at different scales. C3 dead-row norm median is 0.0064, the initialization scale. The one used row in codebook 0 has norm 0.096. Its nearest-code distance to the residual is 0.136 and the second nearest is 0.181, so the pack of untouched rows loses every comparison. Later stages do not repair this: residual L2 falls only from 0.186 to 0.097, and the quantization error remains 0.136, 0.122, 0.097, and 0.083. Nearest and second-nearest distances converge, so stages 1–3 are not splitting off a distinct piece of the residual.

3. Copying a raw residual into a dead row does not make that row the stable winner, and on C3-D it destabilizes the decoder. A residual copied from one training clip, without writing it, beats the incumbent on 3 of 4 frames in C3 stage 0 and on 1 of 4 frames in the later stages. That is not enough to survive a 50-step window of other clips, so the row is counted dead and copied over again. On C3-D the incumbent norm is 12.5 and the copied residual norm is 0.19. The copy is closer on 1 of 4 frames, at mean distance 11.7 against 1.53 for the incumbent. Clearing Adam moments is the correct update for a replaced row. It is not the reason the row is abandoned: an unselected row has a zero moment either way. Repeating the copy is what keeps injecting large vectors.

## Why C3-D reconstruction collapsed

C3 stage-0 residual L2 is 0.186 and the used-code norm is 0.096. Reconstruction standard deviation on this window is 0.006, with correlation about −0.03 for Hindi and 0.01 for English.

C3-D stage-0 residual L2 is 11.70. The used rows in codebook 0 have median norm 8.55, and 251 rows now have norm above 0.05. Reconstruction standard deviation is 0.36 and waveform L1 is 0.27 on the same short window. Correlation is still about 0. The reconstruction gradient norm on the encoder is 60, against 0.0067 for C3. The codebook loss did not explode. The encoder and the few winning rows moved to a large scale together, and the decoder followed them. The straight-through path gives that reconstruction gradient no direct route back onto the unused embeddings, so the table does not fill in behind the scale change.

## Smallest correction

Do not add training steps and do not change the network width. The next experiment, after approval, should stop writing raw residuals into hundreds of rows. Revive at most one unused row per book per step, scale that row to the incumbent row's norm, and keep it exempt from replacement for several windows. The architecture, the 524,288 quantizer parameters, the latency, and the INT8 package stay the same.

If that still leaves one winning row, the following change is an exponential-moving-average codebook update with the same tables. The moving-average state is training-only and is not part of the downloadable package. A smaller codebook or a different quantizer family does not fix a gradient that never reaches unselected rows.
