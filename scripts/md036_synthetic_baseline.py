"""Reproduce the 200-step Candidate C synthetic run on the canonical dataset.

This does not call request_training and does not change the real-data gate.
It stops if that gate is anything other than DENY.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.md036_research import ResearchRunError, load_experiment_config, run_experiment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "experiments" / "md036_candidate_c_synthetic_windows_001.json",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_experiment_config(args.config)
    try:
        payload = run_experiment(ROOT, config, resume=args.resume)
    except ResearchRunError as exc:
        print(f"RESEARCH_RUN_STOPPED {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    final = payload["evaluations"][-1]
    print(
        f"completed_steps={payload['completed_steps']} seconds={payload['seconds']:.3f} "
        f"train_loss={final['train']['loss']:.8f} validation_loss={final['validation']['loss']:.8f}"
    )


if __name__ == "__main__":
    main()
