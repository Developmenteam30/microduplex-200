"""MD-017 experiment design reports. Does not train Candidate C."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduplex.candidate_c_config import configuration_hash, load_config  # noqa: E402
from microduplex.training_gate import evaluate  # noqa: E402

STORED_FROM_MD013 = "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220"
# MD-012 selected the shape. The configuration hash was computed in MD-013 from that shape.
MD012_SHAPE = {
    "temporal_layers": 4,
    "temporal_hidden": 256,
    "temporal_heads": 4,
    "temporal_kv": 2,
    "temporal_ff": 768,
    "depth_layers": 2,
    "depth_hidden": 128,
    "depth_heads": 2,
    "depth_kv": 1,
    "depth_ff": 384,
    "codebooks": 8,
    "parameters": 3982720,
}


def _cell(hardware: dict, device: str, length: int) -> dict:
    return next(row for row in hardware["cells"] if row["device"] == device and row["length"] == length)


def main() -> None:
    loaded = load_config(ROOT / "configs" / "candidate_c_training.yaml")
    recomputed = configuration_hash()
    md013 = json.loads((ROOT / "reports" / "md013_final_verdict.json").read_text(encoding="utf-8"))
    hardware = json.loads((ROOT / "reports" / "md013_hardware_feasibility.json").read_text(encoding="utf-8"))
    cpu = _cell(hardware, "cpu", 1200)
    mps = _cell(hardware, "mps", 1200)
    audio_seconds = 1200 / 75
    cpu_graph = cpu["forward_seconds"] + cpu["backward_seconds"]
    mps_graph = mps["forward_seconds"] + mps["backward_seconds"]
    cpu_seconds_per_audio_hour = cpu_graph / audio_seconds * 3600
    mps_seconds_per_audio_hour = mps_graph / audio_seconds * 3600
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    shape_ok = (
        loaded["temporal"]["layers"] == MD012_SHAPE["temporal_layers"]
        and loaded["temporal"]["hidden"] == MD012_SHAPE["temporal_hidden"]
        and loaded["depth"]["hidden"] == MD012_SHAPE["depth_hidden"]
        and loaded["parameter_count"] == MD012_SHAPE["parameters"]
        and loaded["codebooks"] == 8
    )
    hash_ok = recomputed == loaded["configuration_sha256"] == md013["configuration_sha256"] == STORED_FROM_MD013
    if not hash_ok or not shape_ok:
        raise SystemExit("configuration does not match the MD-012 shape or the MD-013 hash")
    gate = evaluate(ROOT)
    planning = {
        "label": "planning_assumption",
        "not_an_established_requirement": True,
        "scales": {
            "minimum_research_experiment": {
                "hours_per_language": 2,
                "languages": ["hindi", "english", "hinglish"],
                "sessions": 8,
                "speaker_pairs": 8,
                "reason": "2 hours is 540,000 frames at 75 Hz, enough for a loss curve on a speaker-disjoint split. It is not a diversity target.",
            },
            "initial_usable_prototype": {
                "hours_per_language": 20,
                "sessions": 40,
                "speaker_pairs": 40,
                "reason": "Ten times the probe so each language has more than one room and more than one pair. Still not a commercial claim.",
            },
            "commercial_quality_floor": {
                "hours_per_language": 100,
                "sessions": 100,
                "speaker_pairs": 100,
                "reason": "A reviewer-replaceable floor. No listening study has set this number.",
            },
        },
        "annotation_hours_per_recorded_hour": {
            "value": 6,
            "reason": "Unverified planning factor for two speakers plus overlap, interruption, and backchannel marks.",
        },
    }
    reports = ROOT / "reports"
    (reports / "md017_experiment_design.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "executed": False,
                "configuration_sha256_recomputed": recomputed,
                "configuration_sha256_in_yaml": loaded["configuration_sha256"],
                "configuration_sha256_md013": md013["configuration_sha256"],
                "matches_md012_shape": shape_ok,
                "yaml_modified": False,
                "stages": ["A", "B", "C", "D", "E", "F"],
                "hyperparameters": {
                    "status": "proposed_not_validated",
                    "optimizer": "AdamW",
                    "learning_rate": 1e-4,
                    "schedule": "constant",
                    "batch_size": 1,
                    "gradient_accumulation": 1,
                    "weight_decay": 0.01,
                    "grad_clip": 1.0,
                    "epochs": None,
                    "validation": "once per proposed pass",
                    "checkpoint": "once per proposed pass",
                    "seeds": [20261207, 20261208, 20261209],
                    "loss_weights": "MD-010 readiness defaults, not tuned",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md017_compute_estimates.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "source": "reports/md013_hardware_feasibility.json",
                "measured": {
                    "cpu_context_1200_forward_seconds": cpu["forward_seconds"],
                    "cpu_context_1200_backward_seconds": cpu["backward_seconds"],
                    "mps_context_1200_forward_seconds": mps["forward_seconds"],
                    "mps_context_1200_backward_seconds": mps["backward_seconds"],
                    "rss_cpu_after_backward_bytes": cpu["rss_after_backward_bytes"],
                    "rss_mps_after_backward_bytes": mps["rss_after_backward_bytes"],
                    "parameter_bytes": cpu["parameter_bytes"],
                    "gradient_bytes": cpu["gradient_bytes"],
                    "adam_moment_bytes_estimate": cpu["adam_moment_bytes_estimate"],
                    "optimizer_step_included": False,
                    "batch": 1,
                },
                "extrapolation": {
                    "label": "not_a_measured_epoch",
                    "cpu_graph_seconds_per_audio_hour": cpu_seconds_per_audio_hour,
                    "mps_graph_seconds_per_audio_hour": mps_seconds_per_audio_hour,
                    "dataloader_included": False,
                    "codec_encode_included": False,
                    "local_m1_production_training_claimed": False,
                },
                "external_gpu": {
                    "measured": False,
                    "launched": False,
                    "planning_note": "A GPU with at least 16 GB of memory is the planning assumption for a batch above 1. No such device was timed.",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md017_data_requirements.json").write_text(
        json.dumps({"stamp_utc": stamp, "downloaded": False, **planning}, indent=2) + "\n",
        encoding="utf-8",
    )
    (reports / "md017_authorization_status.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "project_status": gate["project_status"],
                "training_status": "TRAINING_BLOCKED",
                "training_authorized": gate["training_authorized"],
                "real_training_executed": gate["real_training_executed"],
                "recruitment_enabled": False,
                "external_dataset_downloads_enabled": False,
                "decision": gate["decision"],
                "gates": gate["gates"],
                "bypass_accepted": gate["bypass_accepted"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md017_final_verdict.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "verdict": "EXPERIMENT_DESIGN_READY_WITH_WARNINGS",
                "project_status": "PROJECT_HOLD",
                "training_status": "TRAINING_BLOCKED",
                "training_authorized": False,
                "real_training_executed": False,
                "recruitment_enabled": False,
                "external_dataset_downloads_enabled": False,
                "configuration_sha256": recomputed,
                "yaml_modified": False,
                "reason": (
                    "The first-run plan is written. Hyperparameters are unvalidated, the epoch time is extrapolated from one batch-1 backward, "
                    "and the hour targets are planning assumptions. The authorization gate still denies training."
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("EXPERIMENT_DESIGN_READY_WITH_WARNINGS", recomputed)
    print("cpu_s_per_audio_hour", round(cpu_seconds_per_audio_hour, 1))
    print("mps_s_per_audio_hour", round(mps_seconds_per_audio_hour, 1))


if __name__ == "__main__":
    main()
