# MD-017 hyperparameter plan

Nothing in this table was tuned on Candidate C. The values in the engine are infrastructure defaults from MD-016. Epoch count is unset on purpose. No optimizer step ran.

| Setting | Proposed | Validated |
| --- | --- | --- |
| Optimizer | AdamW | No |
| Learning rate | 1e-4 | No |
| Schedule | Constant | No |
| Batch size | 1, the only size whose backward fit on this M1 | The fit is measured. The quality of batch 1 is not |
| Gradient accumulation | 1 | No. A later trial could accumulate to imitate a larger batch without holding that batch in memory. That trial was not run |
| Weight decay | 0.01 | No |
| Gradient clip | 1.0 | No |
| Epochs | Unset. A first authorized pass can be one epoch used only as a finite-loss check | No |
| Validation | Once per pass | No |
| Checkpoint | Once per pass, synthetic files still cannot be labeled trained | No |
| Seeds | 20261207, plus 20261208 and 20261209 if a repeat is authorized | The first seed was used for probes. The repeats were not run |
| Codebook and task weights | MD-010 readiness defaults | Not tuned |
| Mixed precision | Off | FP16 was not safe on this stack in MD-011 |

A change to any proposed cell needs its own measured run after the gates open. This note is not that run.
