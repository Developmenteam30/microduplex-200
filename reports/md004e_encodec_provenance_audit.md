# MD-004E EnCodec provenance audit

Read-only audit of the EnCodec code and checkpoint used in MD-004. No checkpoint, adapter, package, or earlier report was modified. This file records evidence. It is not a legal opinion.

Verdict: **BLOCKED**. Commercial clearance is not established for the implementation that was run.

## What was installed

| Item | Evidence |
| --- | --- |
| Import path | `.venv/lib/python3.12/site-packages/encodec` |
| Version | `0.1.1`, from `encodec/__init__.py` and `METADATA` |
| Installer | `encodec-0.1.1.dist-info/INSTALLER` contains `uv` |
| How it was built | `WHEEL` says `Generator: setuptools (84.2.1)`, tag `py3-none-any`. PyPI's 0.1.1 release JSON lists an sdist and no wheel. |
| Requested install | `REQUESTED` is present. `pyproject.toml` has `dependencies = []`. No install command is stored in the project. |
| Download recorded by uv | `~/.cache/uv/sdists-v9/pypi/encodec/0.1.1/revision.http` names `https://files.pythonhosted.org/packages/62/59/e47bbd0542d0e6f4ce9983d5eb458a01d4b42c81e5c410cb9e159b1061ae/encodec-0.1.1.tar.gz` |
| Sdist SHA-256 | `36dde98ccfe6c51a15576476cadfcb3b35a63507b8b8555abd69889a6fba6772`. This matches the PyPI digest. Size 3,736,037 bytes. |
| No VCS URL | `direct_url.json` is absent. |

Every installed `encodec/**/*.py` file and the packaged `licenses/LICENSE` match that sdist byte for byte, and match Git blob IDs of tag `v0.1.1` commit `f1479a65a75c0e49e7e5d85bb1418fd57e6a9d62` (committed 2022-10-25 16:12:57 UTC, 21:42 IST). PyPI upload time is 2022-10-25 16:13:21 UTC (21:43 IST).

`model.py` SHA-256: `c0589162195166cdf6eb48796e008073c4af590c237b622a811e7df2234def93`.

`licenses/LICENSE` SHA-256: `a7950c0fed88e9a177617e3836e9dc0ae4f4a96e59b15c3706de38ace171aca4`.

The licence file is the Creative Commons Attribution-NonCommercial 4.0 text. `METADATA` says `License: Creative Commons Attribution-NonCommercial 4.0 International`. The packaged readme says: "This repository is released under the CC-BY-NC 4.0. license." Source headers say "Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved." and point at that `LICENSE` file. `setup.py` in the sdist sets `license='Creative Commons Attribution-NonCommercial 4.0 International'`.

## Relation to commit 349b729

Commit `349b72939f57cb3bc7b60906c0ee8228c849485d` (2023-04-26 12:17:48 UTC, 17:47 IST) has message "Releasing under the MIT license". Its parent is `6e8d7eda6fff5b0d589d64f063610c7f6044963e` (2023-03-31 13:22:36 UTC, 18:52 IST). The commit changes only `LICENSE`, `README.md`, and `setup.py`. The new `LICENSE` begins "MIT License". Its SHA-256 is `cf9b17822d1fcd4ff32ccbe14183386fb3adf6f2ff92dc184130823f7fc28173`. `setup.py` at that commit says `license='MIT License'`. The readme says the code is released under MIT.

GitHub compare of `f1479a65`...`349b729` reports `ahead` by 19 and `behind` by 0, so tag `v0.1.1` is an ancestor of the MIT commit. It is not the same tree.

Python files do not change between the parent and `349b729`. Eight Python files do change between tag `v0.1.1` and that parent: `__init__.py`, `compress.py`, `distrib.py`, `model.py`, `modules/conv.py`, `quantization/core_vq.py`, `quantization/vq.py`, and `utils.py`.

The installed tree matches PyPI 0.1.1 and GitHub tag `v0.1.1`. It does not match the parent of `349b729`, and it does not match `349b729`. The MIT text is evidence about a later snapshot. It was not the licence file in the environment that ran MD-004.

## Checkpoint

| Item | Evidence |
| --- | --- |
| Path | `/Users/raghunathsingh/.cache/torch/hub/checkpoints/encodec_24khz-d7cc33bc.th` |
| Size | 93,171,529 bytes |
| SHA-256 | `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf` |
| Filename check | The first 8 hex digits are `d7cc33bc`, the prefix `encodec/utils.py` `_check_checksum` compares when `check_hash=True`. |
| Loader URL | `ROOT_URL` in installed `model.py` is `https://dl.fbaipublicfiles.com/encodec/v0/`. The 24 kHz name is `encodec_24khz-d7cc33bc.th`. |
| Remote file | A copy fetched from that URL during this audit is byte-identical. `Content-Length` is 93,171,529. `Last-Modified` is Wed, 19 Oct 2022 13:40:04 GMT (19:10 IST). The ETag is a multipart S3 tag, not a whole-file digest. |
| Sidecars | The torch hub checkpoint directory contains this file and no licence or metadata file. |
| Inside the file | `torch.load` returns a dict of 252 `float32` tensors and nothing else. Groups: encoder 62 tensors, 29,703,168 bytes; quantizer 128 tensors, 33,685,632 bytes; decoder 62 tensors, 29,704,072 bytes. No licence, copyright, dataset, or source string. A `MIT` byte run at offset 63,691,560 sits inside float payload. `MIT License` and `Copyright` are absent. |

The Hugging Face model `facebook/encodec_24khz` (revision `c1dbe2ae3f1de713481a3b3e7c47f357092ee040`) has `cardData.license` null. The README has no licence, copyright, or commercial wording. Its file list is `config.json`, `model.safetensors`, and `pytorch_model.bin`, not this `.th` file. Those Hugging Face weights were not hashed in this audit. `config.json` has no licence field. `_name_or_path` is `ArthurZ/encodec_24khz`.

## Training data named by the paper

The packaged readme cites arXiv:2210.13438 and says the 24 kHz model was "trained on a variety of audio data." The ar5iv HTML of that paper names, for speech, DNS Challenge 4 clean segments and Common Voice; for general audio, AudioSet and FSD50K; for music, Jamendo plus a proprietary music dataset. That is a description in the paper. It is not a licence, and it does not state a right to ship the weights. Dataset terms were not collected in this audit.

## Earlier project statements

These files were not edited.

- `docs/MD004_CODEC_RESEARCH.md` says the repository `LICENSE` is MIT and covers the code, and that the Hugging Face card had no `license` field.
- `docs/MD004_CODEC_COMPARISON.md` says "Code: MIT" and "MIT allows commercial use of the code. Training-data terms were not reviewed."
- `docs/MD004_DECISION_RECORD.md` says "Code is MIT."
- `docs/MD004D_PACKAGE_ACCOUNTING.md` and `docs/MD004D_DECISION_RECORD.md` say the 0.1.1 licence in use is CC BY-NC 4.0 and commercial use is not cleared.

The MIT sentence matches commit `349b729` and later `main`, which this comparison did not find equal to the installed sources. The CC BY-NC sentence matches the installed package and tag `v0.1.1`.

## Adapter

`microduplex/encodec_stream.py` SHA-256 is `b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953`. It is project code, not part of the installed package. The project has no `LICENSE` file. Its grant is UNRESOLVED.

## Provenance matrix

| Component | Exact identity | Evidence | Licence evidence | Commercial status | Missing evidence |
| --- | --- | --- | --- | --- | --- |
| Installed Python package | encodec 0.1.1, sdist SHA-256 `36dde98c…`, tag `v0.1.1` commit `f1479a65…` | File hashes match the sdist and that git tree. uv recorded the PyPI sdist URL. | Packaged `LICENSE` and `METADATA` are CC BY-NC 4.0. | Not cleared. | No recorded install command. No legal reading of the non-commercial clause is made here. |
| GitHub at commit 349b729 | `349b72939f57…`, 2023-04-26 | Commit API. Python unchanged from its parent. Eight Python files differ from the install. | `LICENSE` file is MIT. Readme says the code is MIT. | Not the installed artifact. | Whether that later text reaches back to the 0.1.1 snapshot or the checkpoint. UNRESOLVED. |
| Checkpoint | `encodec_24khz-d7cc33bc.th`, 93,171,529 bytes, SHA-256 `d7cc33bcf1aa…` | Local file matches the Facebook CDN URL named in installed `model.py`. | No licence inside the file or beside it. HF card licence field absent. | Not cleared. | A weight-specific grant. Proof that CC BY-NC, or the later MIT text, applies to these bytes. |
| Training data | Paper names DNS Challenge 4, Common Voice, AudioSet, FSD50K, Jamendo, and a proprietary music set. | ar5iv HTML of arXiv:2210.13438. | None in the checkpoint or the package. | UNRESOLVED. | Dataset licences, consents, and any proprietary-music grant. |
| Local streaming adapter | SHA-256 `b7854f67…` | Hash of `microduplex/encodec_stream.py`. | No project `LICENSE`. | UNRESOLVED. | The project's own grant. |

## Separated questions

Can the MIT-licensed source be used commercially? Commit `349b729` contains an MIT licence for the repository at that commit. That tree is not the installed tree. This audit does not treat the MIT file as a grant for the 0.1.1 sources or the checkpoint. UNRESOLVED for this project.

Can this exact checkpoint be used commercially? No commercial grant was found in the file, next to the file, on the Hugging Face card, or in the package metadata as a weight-specific term. Not cleared. UNRESOLVED which earlier text, if any, a court or the rights holder would apply.

Are the original training-data rights established? No. The paper names the sources, including a proprietary music set. Rights were not reviewed. UNRESOLVED.

Can the checkpoint be redistributed inside a mobile application? No redistribution grant for these weight bytes was found. Not cleared. UNRESOLVED.

## Missing for a later clearance attempt

- A weight licence that names `encodec_24khz-d7cc33bc.th` or its SHA-256 `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`.
- A statement of whether commit `349b729` relicensed already published 0.1.1 weights.
- Terms for DNS Challenge 4, Common Voice, AudioSet, FSD50K, Jamendo, and the proprietary music set, as used to train this checkpoint.
- A project licence for `microduplex/encodec_stream.py`.
