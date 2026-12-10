# MD-029B.7 canonical adapter validation

Verdict: `CANONICAL_ADAPTER_VALIDATED`

Parity tests passed. Eval-only compatibility passed. No training occurred.

Host environment: `.venv-windows-cpu`, Python 3.12.10, PyTorch `2.11.0+cpu`, CUDA unavailable. Dependencies were not changed. `.venv-md029b5-torch222` was not used.

Git baseline before the edit: `1ec6d037d393c825938c0c56ec63d2d578d5b68c`.

## API

`load_training_source("canonical")` reads the frozen artifact. It does not encode waveforms and does not call `generate_dataset`.

`load_training_source("generated", codec)` is the existing MD-028 generator. The caller must pass that name. An unknown name raises `CanonicalDatasetError` with reason `source`.

Validation failures raise `CanonicalDatasetError` and stop. Reasons covered by tests: `missing`, `sha256`, `fingerprint`, `format`, `shape`, `token_range`, `split`, `component_hash`. Invalid fixtures were temporary copies. The real `artifacts/md029b5/dataset.pt` was not rewritten.

Load call: `torch.load(path, map_location="cpu", weights_only=True)`.

## Derived fields

`training_fields` is the implementation `build_example` now calls.

- `companion_input`: same shape and dtype as `companion_tokens`, frame 0 is zero, later frames are the previous companion frame.
- `teacher_codes`: clone of `companion_tokens`.
- `language_id`: `3`, the existing `LANGUAGE_IDS["unspecified"]` entry. This does not claim multilingual competence.

All 12 examples matched those fields and kept the stored token and label values. The dataset fingerprint stayed `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af`.

Splits stayed in `PATTERNS` order: 8 train, 4 validation. Two loads returned the same names.

## Integrity

- Dataset SHA-256 before and after: `f0ffe0e4ffd478fc0aa1b709e2e19f858430141fe0d508c3f4b516275977f216`
- Manifest SHA-256 before and after: `edf35b3e7f4909e520bb2816a5ac21454d220c65dc799fc31e0582f1172e8fdb`
- EnCodec SHA-256 checked in the manifest: `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`
- Fingerprint before and after: `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af`

## Eval-only forward

Fresh `new_candidate()`. The MD-028 checkpoint was not loaded.

- Train loss `7.4822304248809814`, finite, 8 examples
- Validation loss `7.482364296913147`, finite, 4 examples
- Weight fingerprint before and after: `15e4851c2817d80bd9c441ab004035b640ad0beb4bc6fd481de09aae4ad0658e`
- Parameter gradients: none

The loss numbers only show that the adapted tensors pass the existing loss path.

## Future training use

`scripts/md028_train.py` still generates its dataset. When training is explicitly authorized, that call can be replaced with `load_training_source("canonical")`. The returned `train` and `validation` lists are the dicts `evaluate_split` already accepts. This milestone did not change the training script.

## Tests

```
$env:PYTHONPATH = "D:\Projects\microduplex-200"
D:\Projects\microduplex-200\.venv-windows-cpu\Scripts\python.exe -m unittest tests.unit.test_md029b7_canonical_dataset -v
```

`Ran 16 tests in 0.819s` — `OK`.
