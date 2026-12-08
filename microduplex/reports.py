"""Benchmark report builder.

Unmeasured metrics stay null. This module will not invent latency, quality, or memory figures.
"""

from __future__ import annotations

import json
from pathlib import Path


METRIC_SPECS = (
    ("package_size_bytes", "bytes", "Complete neural package size"),
    ("peak_ram_bytes", "bytes", "Peak RAM during the measured run"),
    ("cpu_utilization", "ratio", "CPU utilisation"),
    ("accelerator_utilization", "ratio", "Accelerator utilisation"),
    ("first_audio_latency_seconds", "seconds", "First-audio latency"),
    ("sustained_realtime", "boolean", "Sustained real-time audio processing"),
    ("interruption_response_latency_seconds", "seconds", "Interruption response latency"),
    ("audio_quality", "score", "Audio quality, scale defined by the measurement protocol"),
    ("hindi_quality", "score", "Hindi quality"),
    ("english_quality", "score", "English quality"),
    ("hinglish_quality", "score", "Hinglish quality"),
    ("stability_30_min", "boolean", "Thirty-minute stability"),
    ("battery_and_thermal", "notes", "Battery and thermal behaviour"),
)


def empty_metrics() -> dict:
    metrics = {}
    for name, unit, description in METRIC_SPECS:
        metrics[name] = {
            "value": None,
            "unit": unit,
            "status": "not_measured",
            "description": description,
            "source": None,
        }
    return metrics


def build_report(*, experiment_id: str, system: dict, metrics: dict | None = None, notes: list[str] | None = None) -> dict:
    payload = empty_metrics()
    for name, measurement in (metrics or {}).items():
        if name not in payload:
            raise KeyError(f"Unknown metric {name}")
        _validate_measurement(name, measurement)
        payload[name] = {**payload[name], **measurement}
    return {
        "experiment_id": experiment_id,
        "project": "MicroDuplex-200",
        "target": {
            "neural_package_bytes": 200 * 1000 * 1000,
            "comparison": "strictly_below",
            "status": "target_only",
            "note": "The 200 MB figure is a requirement, not a measured result.",
        },
        "system": system,
        "metrics": payload,
        "full_duplex_claim": False,
        "notes": notes or [],
    }


def _validate_measurement(name: str, measurement: dict) -> None:
    status = measurement.get("status")
    if status not in {"not_measured", "measured", "not_applicable"}:
        raise ValueError(f"{name} has an unknown status")
    if status == "measured" and "value" not in measurement:
        raise ValueError(f"{name} is marked measured without a value")
    if status != "measured" and measurement.get("value") is not None:
        raise ValueError(f"{name} has a value but is not marked measured")


def render_markdown(report: dict) -> str:
    lines = [
        f"# {report['experiment_id']} benchmark report",
        "",
        f"Project: {report['project']}",
        "",
        "Neural package target: strictly below 200 MB (200000000 bytes). This target is not a measured result.",
        "",
        "| Metric | Status | Value | Unit |",
        "| --- | --- | --- | --- |",
    ]
    for name, metric in report["metrics"].items():
        value = "—" if metric["value"] is None else metric["value"]
        lines.append(f"| {name} | {metric['status']} | {value} | {metric['unit']} |")
    if report.get("notes"):
        lines.extend(["", "## Notes", ""])
        lines.extend(f"- {note}" for note in report["notes"])
    lines.append("")
    return "\n".join(lines)


def write_report(report: dict, json_path: Path, markdown_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")
