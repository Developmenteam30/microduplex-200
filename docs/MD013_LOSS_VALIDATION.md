# MD-013 loss validation

The MD-010 joint loss runs on Candidate C tensors. The targets in this check are synthetic ids. They are not a corpus. No coefficient was tuned. The readiness weights remain codes 1.0, user activity 0.2, companion activity 0.2, turn 0.2, distillation 0.0, and codebook weights 8, 7, 6, 5, 4, 3, 2, 1 before normalization. A later run has to choose weights from evidence. These numbers are not that evidence.

| Objective | Output | Target | Mask | Loss | Missing labels |
| --- | --- | --- | --- | --- | --- |
| Eight codebooks | `[batch, time, 8, 1024]` | `[batch, time, 8]` int64 in 0..1023 | `[batch, time, 8]` | cross-entropy, mean over labeled positions, then the codebook weights | a false mask is unlabeled and contributes 0 |
| User activity | `[batch, time, 2]` | 0 or 1 | `[batch, time]` | binary cross-entropy on logit 1 minus logit 0 | unlabeled frames are dropped before the mean |
| Companion activity | `[batch, time, 2]` | 0 or 1 | `[batch, time]` | same binary cross-entropy | same |
| Turn | `[batch, time, 4]` | 0..3 | `[batch, time]` | cross-entropy | same |
| Distillation | hidden `[batch, time, 256]` | a tensor of that same shape | `[batch, time]` | masked mean squared error | weight 0, so the term stays absent |

Reduction is the mean of the labeled positions. An all-false mask returns a zero that does not require grad. Putting 99, 7, 9, or 5000 on those masked positions did not raise and did not enter the mean. A labeled activity target of 2 did raise. Batch size 1 and a length-5 batch with a partial mask both produced a finite loss. The partial mask labeled 48 codebook positions.

A labeled backward filled gradients on all 67 parameter tensors and changed 0 parameter values. No optimizer update ran.

Numerical results on the synthetic labeled batch were finite. That is a graph check, not a training curve.
