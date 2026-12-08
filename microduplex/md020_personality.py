"""System-level personality presets. These are not Candidate C weights."""

from __future__ import annotations

PRESETS = {
    "friend": {
        "tone": "casual",
        "formality": "low",
        "warmth": "high",
        "humor": "light",
        "response_frames": 12,
        "style": "peer",
        "language_preference": "match_user",
        "pace": "moderate",
        "yield_on_interrupt": True,
        "backchannel_frames": 2,
    },
    "assistant": {
        "tone": "clear",
        "formality": "medium",
        "warmth": "medium",
        "humor": "rare",
        "response_frames": 16,
        "style": "task",
        "language_preference": "match_user",
        "pace": "steady",
        "yield_on_interrupt": True,
        "backchannel_frames": 1,
    },
    "girlfriend": {
        "tone": "affectionate",
        "formality": "low",
        "warmth": "high",
        "humor": "playful",
        "response_frames": 14,
        "style": "close",
        "language_preference": "match_user",
        "pace": "relaxed",
        "yield_on_interrupt": True,
        "backchannel_frames": 2,
    },
    "wife": {
        "tone": "familiar",
        "formality": "low",
        "warmth": "high",
        "humor": "dry",
        "response_frames": 14,
        "style": "household",
        "language_preference": "match_user",
        "pace": "moderate",
        "yield_on_interrupt": True,
        "backchannel_frames": 2,
    },
}


def personality(name: str) -> dict:
    if name not in PRESETS:
        raise KeyError(name)
    chosen = dict(PRESETS[name])
    chosen["name"] = name
    chosen["learned_by_candidate_c"] = False
    return chosen
