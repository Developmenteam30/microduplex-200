# MicroDuplex-200

Phase 1 research workspace for a full-duplex student model whose combined neural assets must stay strictly under 200 MB (200,000,000 bytes).

MD-001 records the teachers. MD-002 chooses the student contract. MD-003 builds three causal codec sizes and does not train the dialogue model. No teacher weights have been downloaded. A noise step is not a listening result.

## Layout

- `configs/` — machine, evaluation, and model catalog.
- `docs/` — sourced research notes and the download-approval list.
- `microduplex/` — inspection, manifest validation, and report code.
- `evaluation/` — duplex scenario definitions.
- `datasets/` — manifest schema and validator. No recordings are included.
- `benchmarks/` — metric names and package-size measurement.
- `research/` — codec identity, teacher compatibility, and runtime options.
- `scripts/` — command-line entry points.
- `reports/` — reports produced on this machine.
- `tests/` — unit and integration tests that use synthetic WAV files.

## Commands

From this directory:

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 scripts/inspect_environment.py
PYTHONPATH=. python3 scripts/inspect_models.py
PYTHONPATH=. python3 scripts/generate_report.py --json-out reports/md001_benchmark.json --markdown-out reports/md001_benchmark.md
```

Dataset and package commands need a path you supply. They do not create recordings or download weights.

## Status

Later milestones are indexed in `docs/milestones/INDEX.md`. The 200 MB target is a requirement. Nothing in this repository measures a student that meets it. The published Mimi file bundled with both teachers is 384,644,900 bytes. MD-002's 107 MB figure is a design cap, not a built model. MD-003 is not started.
