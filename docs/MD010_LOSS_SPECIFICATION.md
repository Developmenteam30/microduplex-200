# MD-010 loss specification

Eight codebook cross-entropies, a user-activity binary cross-entropy, a companion-activity binary cross-entropy, a 4-way turn cross-entropy, and an optional hidden distillation term.

Activity uses the 2-logit head as one score, `logit_active - logit_silent`, with binary cross-entropy on targets that are 0 or 1. Turn uses cross-entropy on classes 0..3. Each term has a mask. A frame with a false mask is unlabeled. The mean is taken over the true positions. An all-false mask contributes 0 and is reported as unlabeled. A positive weight with a missing target raises. The function does not invent a zero label.

Codebook weights, coarse to fine, before normalization: [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]. An unlabeled book stays at zero and does not receive the weight of a labeled book.

Term weights: {"codes": 1.0, "user_activity": 0.2, "companion_activity": 0.2, "turn": 0.2, "distill": 0.0}. `L_total` is the sum of the weighted labeled terms.

The synthetic check matched the cached temporal step within max abs 1.490e-08. A backward pass changed 0 parameters. The targets in that check were synthetic ids, marked as such, and are not a corpus.
