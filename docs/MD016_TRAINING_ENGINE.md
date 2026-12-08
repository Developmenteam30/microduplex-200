# MD-016 training engine

No epoch ran. Candidate C received no optimizer step.

Stored settings, not a tuned schedule: seed `20261207`, AdamW learning rate `1e-4`, weight decay `0.01`, gradient clip `1.0`, accumulation steps `1`, constant scheduler, early stopping unset. Mixed precision is false because FP16 was not verified safe on this stack in MD-011. The device preference is CPU. MPS is not assumed to be faster.

`build_optimizer` and `apply_step` raise if the module is `DialogueD1` or `ExperimentalDialogue`. The only module they accept is `DisposableProbe`, a single linear map used to prove that clip, step, and zero-grad run. Those weights are saved only under the synthetic checkpoint format, with `trained: false`, and only outside a production checkpoint directory.

The loss path is the existing joint loss: eight codebook cross-entropies, two activity terms, and the four-way turn term. Overlap, interruption, and backchannel heads can be passed in, and their weights are 0, so an absent label does not become a negative example. Distillation stays disabled. An activity target outside `{0, 1}` on a labeled frame raises. A false mask is unlabeled, including when the stored target is a sentinel.

A labeled synthetic backward fills a gradient on the codebook logits. That backward is not an optimizer step and it is not run on Candidate C by the engine.
