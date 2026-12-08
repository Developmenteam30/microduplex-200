"""Evaluation slots. Conversational scores are not computed from synthetic fixtures."""

from __future__ import annotations

CONVERSATIONAL_METRICS = (
    "hindi_response",
    "english_response",
    "hinglish_code_switching",
    "turn_taking_accuracy",
    "interruption_response_latency",
    "overlap_handling",
    "backchannel_timing",
    "simultaneous_continuity",
    "conversation_stability",
)


def technical_slot(*, parameter_count: int, package_bytes: int) -> dict:
    return {
        "kind": "technical_interface",
        "parameter_count": parameter_count,
        "package_bytes": package_bytes,
        "frame_deadline_ms": 13.333,
        "deadline_weakened": False,
        "latency_source": "MD-012 Mac measurements remain the inference reference; this milestone did not replace them",
    }


def conversational_slot() -> dict:
    return {
        "kind": "conversational_interface",
        "scored": False,
        "reason": "Synthetic fixtures do not produce conversational quality scores.",
        "metrics": {name: None for name in CONVERSATIONAL_METRICS},
        "full_duplex_claimed": False,
    }


def separation() -> dict:
    return {
        "pipeline_tests": "synthetic fixtures",
        "model_inference_tests": "MD-012 timings, not repeated as a quality claim",
        "audio_quality_tests": "not scored",
        "conversational_quality_tests": "not scored",
        "real_device_validation": "not measured",
    }
