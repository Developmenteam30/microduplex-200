# MD-003C3 gradient analysis

Gradients were measured on two Hindi and two English training clips, four frames each. The optimizer was not stepped. The checkpoints were not saved. The loss terms were differentiated separately.

The straight-through value is `latent + (quantized - latent).detach()`. Reconstruction loss therefore reaches the encoder and stops before the embedding tables. The codebook loss uses `residual.detach()`, so its gradient reaches the selected embedding rows and not the encoder. The commitment loss uses `chosen.detach()`, so its gradient reaches the encoder and not the embeddings.

## Measured gradient routing

| Term | C3 encoder grad norm | C3 codebook-0 rows with grad | C3-D encoder grad norm | C3-D codebook-0 rows with grad |
| --- | ---: | ---: | ---: | ---: |
| Reconstruction L1 | 0.0067 | 0 | 60.05 | 0 |
| Codebook MSE | 0 | 1 | 0 | 4 |
| Commitment, weight 0.25 | 0.0045 | 0 | 2.52 | 0 |

On C3 the codebook-loss row counts across the four books are 1, 3, 4, and 3. Those are the rows assigned in the four-frame batch. Every other row has a gradient of exactly zero. C3-D behaves the same way with a few more winners. Nothing in the reconstruction or commitment term fills the rest of the table.

The codebook-loss gradient norm on a C3 winning row is about 0.0016. It is small and finite. Gradients on the embeddings do not vanish inside the selected row, and they do not explode. They are absent everywhere else.

C3-D is different on the encoder. The reconstruction gradient norm is about 9,000 times the C3 value. The commitment gradient also rises, from 0.0045 to 2.52. There is no gradient clipping in the trainer. The encoder is receiving a large reconstruction signal while the codebook still updates only the handful of selected rows.

## Are the optimizer and the quantizer fighting?

They are not writing opposite gradients into the same embedding row. Reconstruction never enters the embedding. The conflict is between two updates that meet only at the detached boundary: the encoder is driven by reconstruction and commitment, and the selected code is driven toward a detached copy of the residual. Unselected codes are spectators. Once C3-D's encoder residual grew to L2 11.7, the reconstruction gradient grew with it, and the unused rows still had nothing to follow.

The saved C3 Adam state agrees with the live gradients. Nonzero first moments exist on 7, 11, 21, and 29 rows. C3-D has no optimizer state in its checkpoint, so its moments cannot be inspected. The moment reset in the recovery code is consistent with Adam: a replaced row should not keep the moment of a previous vector. That reset does not create a gradient for a row that the next batches do not select.
