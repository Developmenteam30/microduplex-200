"""Mobile runtime plan. No device in this session was measured."""

from __future__ import annotations


def feasibility() -> dict:
    return {
        "android": {"status": "NOT_TESTED", "reason": "No Android device was attached."},
        "ios": {"status": "NOT_TESTED", "reason": "No iPhone was attached."},
        "m1_result_is_mobile_result": False,
        "abstractions": [
            "model load",
            "microphone capture",
            "speaker playback",
            "session state",
            "package path",
        ],
        "neural_package_limit_bytes": 200_000_000,
        "offline_required": True,
        "battery": "NOT_TESTED",
    }
