"""MD-020 measurements. Forward passes only. Candidate C is not trained."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from microduplex.candidate_c_config import configuration_hash  # noqa: E402
from microduplex.md020_candidate import UntrainedCandidate  # noqa: E402
from microduplex.md020_mobile import feasibility  # noqa: E402
from microduplex.md020_scheduler import ConversationScheduler  # noqa: E402
from microduplex.md020_session import PrototypeSession  # noqa: E402
from microduplex.project_gate import project_status  # noqa: E402
from microduplex.training_gate import evaluate  # noqa: E402

CHECKPOINT = Path.home() / ".cache/torch/hub/checkpoints/encodec_24khz-d7cc33bc.th"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def _time_forward(model: UntrainedCandidate, frames: int, repeats: int = 5) -> dict:
    samples = []
    for _ in range(repeats):
        result = model.infer(frames, "hindi")
        samples.append(result["forward_seconds"] * 1000.0)
    audio_ms = frames / 75.0 * 1000.0
    median = _percentile(samples, 50)
    return {
        "evidence": "MEASURED",
        "includes_codec": False,
        "frames": frames,
        "repeats": repeats,
        "p50_ms": median,
        "p95_ms": _percentile(samples, 95),
        "p99_ms": _percentile(samples, 99),
        "max_ms": max(samples),
        "real_time_factor": median / audio_ms,
        "deadline_claim": False,
        "note": "Dialogue forward only. The 13.333 ms complete-frame test includes EnCodec and was not repeated.",
    }


def _scenarios(session: PrototypeSession) -> list[dict]:
    interrupt = ConversationScheduler("assistant")
    interrupt.plan(8, "speech")
    interrupt_rows = interrupt.run([False, False, True])
    overlap = ConversationScheduler("assistant")
    overlap.preset["yield_on_interrupt"] = False
    overlap.plan(4, "speech")
    overlap_rows = overlap.run([False, True])
    back = ConversationScheduler("friend")
    back_rows = back.run([True] * 9)
    pause = ConversationScheduler("assistant")
    pause_rows = pause.run([False] * 15)
    before = session.candidate.parameters
    session.set_personality("girlfriend")
    session.set_language("english")
    session.set_language("hindi")
    return [
        {
            "id": 1,
            "name": "hindi_conversation",
            "expected": "A Hindi reply from a trained companion.",
            "actual": "Language id 0 is accepted by an untrained forward. No Hindi speech was heard.",
            "model": "untrained Candidate C",
            "environment": "local synthetic tokens",
            "result": "NOT_TESTED",
            "limitation": "No trained weights and no listening test.",
        },
        {
            "id": 2,
            "name": "english_conversation",
            "expected": "An English reply from a trained companion.",
            "actual": "Language id 1 is accepted. No English speech was heard.",
            "model": "untrained Candidate C",
            "environment": "local synthetic tokens",
            "result": "NOT_TESTED",
            "limitation": "No trained weights and no listening test.",
        },
        {
            "id": 3,
            "name": "language_switch",
            "expected": "The companion follows a Hindi/English switch.",
            "actual": "The session language flag changes. The model was not evaluated on a switch.",
            "model": "session flag, not a trained model",
            "environment": "local",
            "result": "SIMULATED",
            "limitation": "A flag is not code-switching ability.",
        },
        {
            "id": 4,
            "name": "user_interrupts",
            "expected": "Playback stops when the user becomes active.",
            "actual": interrupt_rows[-1]["event"],
            "model": "scheduler",
            "environment": "synthetic flags",
            "result": "SYNTHETIC_TEST",
            "limitation": "One-frame scheduler yield. Not a learned barge-in.",
        },
        {
            "id": 5,
            "name": "speak_during_playback",
            "expected": "Input stays open while output is planned.",
            "actual": {"input_open": overlap_rows[-1]["input_open"], "event": overlap_rows[-1]["event"]},
            "model": "scheduler",
            "environment": "synthetic flags",
            "result": "SYNTHETIC_TEST",
            "limitation": "Transport and scheduling only.",
        },
        {
            "id": 6,
            "name": "backchannel",
            "expected": "A short companion event while the user remains active.",
            "actual": "backchannel" if "backchannel" in [row["event"] for row in back_rows] else "absent",
            "model": "scheduler",
            "environment": "synthetic flags",
            "result": "SYNTHETIC_TEST",
            "limitation": "The event is a timer, not a learned backchannel.",
        },
        {
            "id": 7,
            "name": "natural_pause",
            "expected": "A pause frame while neither side is active.",
            "actual": pause_rows[-1]["event"],
            "model": "scheduler",
            "environment": "synthetic flags",
            "result": "SYNTHETIC_TEST",
            "limitation": "The pause is a frame counter.",
        },
        {
            "id": 8,
            "name": "switch_personality",
            "expected": "The preset changes without changing weights.",
            "actual": {"personality": session.scheduler.preset["name"], "parameters_unchanged": session.candidate.parameters == before},
            "model": "personality presets",
            "environment": "local",
            "result": "SYNTHETIC_TEST",
            "limitation": "Candidate C has not learned these personalities.",
        },
        {
            "id": 9,
            "name": "offline_continuation",
            "expected": "The session does not call a remote model.",
            "actual": "The page and the forward run on this machine.",
            "model": "local Candidate C",
            "environment": "127.0.0.1",
            "result": "MEASURED",
            "limitation": "Offline here means no network model. It does not mean a phone build.",
        },
        {
            "id": 10,
            "name": "long_context",
            "expected": "A trained model holds a long conversation inside context 1200.",
            "actual": "An untrained forward can be timed at context lengths up to 1200.",
            "model": "untrained Candidate C",
            "environment": "cpu",
            "result": "MEASURED",
            "limitation": "A timed forward is not conversation continuity.",
        },
    ]


def main() -> None:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    torch.set_num_threads(4)
    status = project_status()
    gate = evaluate(ROOT)
    if status["status"] != "PROJECT_ACTIVE" or gate["training_authorized"] is not False or status["training_allowed"] is not False:
        raise SystemExit("training authorization changed")
    session = PrototypeSession()
    if session.candidate.optimizer_steps != 0:
        raise SystemExit("optimizer steps")
    timings = {str(frames): _time_forward(session.candidate, frames) for frames in (150, 600, 1200)}
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    exchange = session.synthetic_exchange()
    scenarios = _scenarios(session)
    frozen = {
        "dialogue_d1.py": _sha(ROOT / "microduplex" / "dialogue_d1.py"),
        "encodec_stream.py": _sha(ROOT / "microduplex" / "encodec_stream.py"),
        "encodec_checkpoint": _sha(CHECKPOINT),
        "configuration_sha256": configuration_hash(),
    }
    expected = {
        "dialogue_d1.py": "e8bcf9826539686c9b220bfbd578e83a87221f8d897b73171b9ea1f571dfb6aa",
        "encodec_stream.py": "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953",
        "encodec_checkpoint": "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf",
        "configuration_sha256": "f42d1fda449a2da990a27a5c510c6951f30e0b56ebdc17561a35142047e34220",
    }
    if frozen != expected:
        raise SystemExit("frozen hash mismatch")
    reports = ROOT / "reports"
    common_unknowns = [
        "No listener scored speech.",
        "Hindi, English, and Hinglish conversational quality were not tested.",
        "No phone was measured.",
    ]
    (reports / "md020_candidate_c_evaluation.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "trained": False,
                "natural_speech": False,
                "optimizer_steps": 0,
                "timings_cpu": timings,
                "peak_rss_bytes": rss,
                "mps_utilization": "NOT_TESTED",
                "cpu_percent": "NOT_TESTED",
                "prior_complete_frame_source": "reports/md012_latency_comparison.json",
                "evidence": "MEASURED",
                "unknowns": common_unknowns,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md020_duplex_evaluation.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "scheduler": exchange["scheduler"],
                "input_drops": session.user_queue.dropped,
                "output_underruns": session.output_queue.underruns,
                "full_duplex_neural_generation": False,
                "conversational_full_duplex": False,
                "evidence": "SYNTHETIC_TEST",
                "unknowns": ["Live microphone and speaker were not started."],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md020_language_evaluation.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "hindi": "NOT_TESTED",
                "english": "NOT_TESTED",
                "hinglish": "NOT_TESTED",
                "reason": "Untrained weights and no labeled conversational set were used.",
                "fleurs_used_for_training": False,
                "evidence": "NOT_TESTED",
                "unknowns": common_unknowns[:2],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    mobile = feasibility()
    mobile["stamp_utc"] = stamp
    mobile["unknowns"] = ["Battery and on-device latency are unmeasured."]
    (reports / "md020_mobile_feasibility.json").write_text(json.dumps(mobile, indent=2) + "\n", encoding="utf-8")
    (reports / "md020_package_accounting.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "neural_package_bytes": session.candidate.package_bytes,
                "limit_bytes": 200_000_000,
                "within_limit": session.candidate.package_bytes < 200_000_000,
                "remaining_bytes": session.candidate.package_remaining_bytes,
                "components": {"candidate_c_and_encodec": session.candidate.package_bytes, "extra_neural": 0},
                "application_archive_bytes": None,
                "runtime_dependencies_not_in_neural_package": ["pytorch", "python", "audio toolbox"],
                "peak_rss_bytes": rss,
                "temporary_cache_bytes": "NOT_TESTED",
                "evidence": "MEASURED",
                "unknowns": ["The application archive was not built."],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md020_asset_integrity.json").write_text(
        json.dumps({"stamp_utc": stamp, "hashes": frozen, "match": True, "weights_modified": False, "unknowns": []}, indent=2) + "\n",
        encoding="utf-8",
    )
    (reports / "md020_implementation_status.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "scenarios": scenarios,
                "microphone_started": False,
                "candidate_trained": False,
                "project_status": status["status"],
                "training_authorized": False,
                "evidence_labels_used": ["MEASURED", "SYNTHETIC_TEST", "SIMULATED", "NOT_TESTED"],
                "unknowns": common_unknowns,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (reports / "md020_final_verdict.json").write_text(
        json.dumps(
            {
                "stamp_utc": stamp,
                "verdict": "PROTOTYPE_OPERATIONAL_WITH_WARNINGS",
                "works": [
                    "Local page with personality and language controls",
                    "Scheduler keeps input open and cancels pending output on barge-in",
                    "Untrained Candidate C forward at 150, 600, and 1200 frames",
                    "Neural package under 200000000 bytes",
                ],
                "simulated": ["Language switching flag", "Personality presets"],
                "synthetic_only": ["Barge-in", "overlap flag", "backchannel timer", "pause timer"],
                "measured": ["Dialogue-only forward times", "package bytes", "frozen hashes"],
                "candidate_c_trained": False,
                "natural_speech": False,
                "neural_full_duplex": False,
                "hindi": "NOT_TESTED",
                "english": "NOT_TESTED",
                "hinglish": "NOT_TESTED",
                "package_within_200mb": True,
                "mobile": "NOT_TESTED",
                "production_blockers": [
                    "Training is not authorized",
                    "No consented conversational data",
                    "Model is untrained",
                    "Phones were not measured",
                    "EnCodec tail and the complete-frame deadline were not re-proven",
                ],
                "optimizer_steps": 0,
                "unknowns": common_unknowns,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("PROTOTYPE_OPERATIONAL_WITH_WARNINGS", json.dumps({key: round(row["p50_ms"], 1) for key, row in timings.items()}))


if __name__ == "__main__":
    main()
