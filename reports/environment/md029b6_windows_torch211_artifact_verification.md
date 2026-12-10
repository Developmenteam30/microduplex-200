# MD-029B.6 artifact verification on Windows PyTorch 2.11.0+cpu

Verdict: `CANONICAL_ARTIFACT_VERIFIED_ON_TORCH211`

Environment: `.venv-windows-cpu`. PyTorch `2.11.0+cpu`. CUDA unavailable. Dependencies were not reinstalled. `.venv-md029b5-torch222` was not used.

No training, optimizer construction, optimizer step, or backward pass occurred. The artifact and the historical fingerprint were not modified.

## Integrity

`artifacts/md029b5/dataset.pt` exists.

- Size: 288546
- SHA-256: `f0ffe0e4ffd478fc0aa1b709e2e19f858430141fe0d508c3f4b516275977f216`

`artifacts/md029b5/manifest.json`

- File SHA-256: `edf35b3e7f4909e520bb2816a5ac21454d220c65dc799fc31e0582f1172e8fdb`
- `fingerprint`: `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af`
- `dataset_sha256`: `f0ffe0e4ffd478fc0aa1b709e2e19f858430141fe0d508c3f4b516275977f216`
- `encodec_sha256`: `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf`
- `format`: `md029b5-synthetic-dataset-1`
- Recorded producer: `torch` `2.2.2+cpu`

The same three hashes were measured again after the load and the eval-only forward.

## Load

`torch.load(path, map_location="cpu", weights_only=True)` returned the payload. Safety restrictions were left on.

- Format: `md029b5-synthetic-dataset-1`
- Stored fingerprint: `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af`
- `dataset_fingerprint` of the loaded examples: `9681b1d478630511b616ea5a8b88ce5f2b010a3a044ab2150c8941d1daab20af`
- Examples: 12, names and order equal to `PATTERNS`
- Splits: 8 train, 4 validation
- Token shape `(150, 8)`, dtype `torch.int64`, ids in `0..1023`
- Activity and turn shape `(150,)`, dtype `torch.int64`
- Activity values in `{0, 1}`; turn values in `{0, 1, 2, 3}`
- Per-example component hashes match the manifest

Stored keys are `name`, `split`, `user_tokens`, `companion_tokens`, `user_activity`, `companion_activity`, and `turn`.

## Training interface

The current train script obtains examples from `generate_dataset`, which encodes waveforms. `forward_loss` then requires `companion_input`, `teacher_codes`, and `language_id`. Those keys are absent from the artifact, so the file is not a direct argument to `forward_loss`.

`build_example` already defines the missing fields without a second encode:

- `companion_input` is zeros at frame 0 and `companion_tokens` shifted by one frame afterward
- `teacher_codes` is a clone of `companion_tokens`
- `language_id` is `3`

A future authorized change can load this file, add those three fields, and skip regeneration. It does not require an architecture change, an EnCodec pass, or a rewrite of the stored tokens or labels. This task did not make that change.

## Eval-only path

`evaluate_split` is eval mode plus `torch.no_grad()`. It was run on a new Candidate C from `new_candidate()`. The MD-028 checkpoint was not loaded, so these losses are not the trained model.

- Train: loss `7.4822304248809814`, finite, 8 examples
- Validation: loss `7.482364296913147`, finite, 4 examples
- Every parameter grad was `None`
- Weight fingerprint was unchanged

This checks that the tensors, after the derived fields above, pass the existing loss path. It is not a quality or speech result.

## Tests

```
$env:PYTHONPATH = "D:\Projects\microduplex-200"
D:\Projects\microduplex-200\.venv-windows-cpu\Scripts\python.exe -m unittest tests.unit.test_md029b6_artifact -v
```

`Ran 7 tests in 0.582s` — `OK`.
