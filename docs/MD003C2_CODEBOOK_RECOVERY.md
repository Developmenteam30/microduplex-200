# MD-003C2 codebook recovery

The original checkpoint `checkpoints/md003b3/c3/best.pt` is read and not written. Its SHA-256 is `cb18c98739d666cb61f0078800b5932740b65e87a67b084939f0bbd4d65fd497`.

## Quantizer that is actually in C3

`ResidualVectorQuantizer` is residual vector quantization over four `nn.Embedding` tables, each 1024 by 128. The forward pass picks the nearest entry, adds the codebook loss `mse(chosen, residual.detach())` and the commitment loss `0.25 * mse(residual, chosen.detach())`, then subtracts the chosen vector from the residual before the next book. The decoder sees `latent + (quantized - latent).detach()`, so the forward value is the sum of the chosen entries and the encoder still receives gradient.

There is no EMA codebook, no decay, and no usage counter inside the quantizer. An entry that is never chosen receives no gradient. That is the collapse mechanism: codebook 0 stays on one entry because the other 1023 rows never move.

## Recovery rule

`DeadCodeRecovery` watches 50 training steps. An entry is inactive when its assignment count in that window is below 1. Healthy entries, those with at least one assignment, are not replaced.

For each inactive entry, the replacement is the next stored residual that entered that same codebook stage during the window, up to 256 residuals per book. Stage 0 receives the encoder latent. Later stages receive the residual after the previous books have been subtracted. A replacement that is not finite is skipped. The copied row is a detached tensor, so the straight-through path is unchanged.

Adam's first and second moments for a replaced row are set to zero. The moments of healthy rows are left alone. There is no EMA count or sum to update. Revival records are written to the training log and to `reports/md003c2_codebook_usage.json`.

C3-D trains in `checkpoints/md003c2/c3d/`. The original directory is refused as a destination.
