# Licence and attribution audit

This is a research record of the licences printed by the projects. It is not a legal opinion or a clearance to ship a commercial model.

## What was read

| Item | Licence found | Source |
| --- | --- | --- |
| Moshi Python package | MIT | https://github.com/kyutai-labs/moshi/blob/main/moshi/LICENSE and the repository README |
| Moshi Rust backend | Apache-2.0 | https://github.com/kyutai-labs/moshi/blob/main/rust/LICENSE and the README |
| Moshi web client | MIT, as stated by the README | README licence section. The client licence file was not opened separately. |
| Moshi and Mimi weights | CC-BY-4.0 | README, `kyutai/moshiko-pytorch-bf16` card, `kyutai/mimi` card |
| `moshi-finetune` | Apache-2.0 | https://github.com/kyutai-labs/moshi-finetune/blob/main/LICENSE |
| `mistral-finetune`, credited by moshi-finetune | Apache-2.0, as stated in the moshi-finetune acknowledgements | moshi-finetune README |
| Human-1 weights | CC-BY-4.0 | Hugging Face model API and model card |
| Human-1 training audio | Not stated on the pages reviewed | Model card and research page describe the corpus. They do not attach an open-data licence. |
| Fisher and other Moshi training sets | Not released as Moshi's pre-training set. Fisher has its own terms, which were not re-audited here. | Moshi FAQ: pre-training dataset will not be released. |

The repository root `LICENSE` URL for Moshi returned 404. The Python and Rust licences above are the files that did resolve.

## Attribution that a later derivative needs to keep visible

CC-BY-4.0 requires credit, a link to the licence, and an indication of changes. For these teachers that means crediting Kyutai for Moshi and Mimi, and Josh Talks for Human-1 if those weights or a derivative of them are used. The Moshi README also asks for the paper citation. Human-1's card asks for its own citation and says the work is built on Moshi.

Apache-2.0 and MIT code have their own notice requirements if that code is redistributed. Distilling from outputs without copying code is a different set of facts, and this audit does not decide it.

## Uses the authors mark as out of scope

Both model cards say the models are research systems, not tools for impersonation, and not systems they recommend for professional advice. Human-1 repeats that limitation.

## Open licence questions

- Whether a student trained on teacher audio tokens is a CC-BY derivative of the weights.
- Whether Human-1 training recordings can be reused. No grant was found.
- Whether the synthetic Moshi voices carry any extra restriction beyond CC-BY-4.0. The card says the single-voice training choice is a safeguard, not a separate licence.
- Dataset licences inside `kyutai/DailyTalkContiguous`, which moshi-finetune names as a 14 GB example. That dataset was not downloaded and its licence text was not opened.

No weight file was copied into this repository.
