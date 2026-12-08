"""Full-duplex evaluation definitions.

These definitions name what must be measured later. They do not contain scores.
A sequential ASR-then-TTS pipeline cannot be marked full-duplex here.
"""

from __future__ import annotations


SCENARIOS = (
    {
        "id": "A",
        "name": "simultaneous_input_and_output",
        "question": "Are user audio and model audio processed during the same time window?",
        "required_evidence": ["concurrent_input_stream", "concurrent_output_stream"],
        "metrics": ["streams_overlap_in_time"],
        "full_duplex_gate": True,
    },
    {
        "id": "B",
        "name": "user_interruption",
        "question": "When the user speaks over the model, does the model detect the barge-in and yield?",
        "required_evidence": ["user_speech_onset", "model_speech_active_before_onset", "model_yield_time"],
        "metrics": ["detection_time_seconds", "time_to_yield_seconds", "response_appropriate"],
        "full_duplex_gate": False,
    },
    {
        "id": "C",
        "name": "backchannels",
        "question": "Does the model produce a short acknowledgement while the user continues speaking?",
        "required_evidence": ["user_speech_continues", "short_model_acknowledgement"],
        "metrics": ["backchannel_present", "user_turn_continues"],
        "full_duplex_gate": False,
    },
    {
        "id": "D",
        "name": "overlapping_speech",
        "question": "Can both speakers be active together without forcing a turn boundary?",
        "required_evidence": ["simultaneous_voiced_intervals"],
        "metrics": ["overlap_duration_seconds"],
        "full_duplex_gate": False,
    },
    {
        "id": "E",
        "name": "turn_yielding",
        "question": "Does the model stop or adapt when the user takes the floor?",
        "required_evidence": ["user_floor_taken", "model_adaptation"],
        "metrics": ["yield_time_seconds", "continued_over_user"],
        "full_duplex_gate": False,
    },
    {
        "id": "F",
        "name": "language_switching",
        "question": "How does the model behave across Hindi, English, Hinglish, and mid-sentence switches?",
        "required_evidence": ["language_label", "audio"],
        "metrics": ["language_condition", "switch_handled"],
        "conditions": [
            "hindi",
            "english",
            "hinglish",
            "hindi_to_english",
            "english_to_hindi",
            "mid_sentence_code_switch",
        ],
        "full_duplex_gate": False,
    },
)


def scenario_by_id(scenario_id: str) -> dict:
    for scenario in SCENARIOS:
        if scenario["id"] == scenario_id:
            return scenario
    raise KeyError(scenario_id)


def assess_full_duplex(evidence: dict) -> dict:
    """Return a claim decision from evidence flags. Missing evidence is not a pass."""
    pipeline = evidence.get("pipeline")
    if pipeline == "sequential_asr_tts":
        return {
            "full_duplex": False,
            "reason": "Sequential ASR and TTS do not demonstrate concurrent audio input and output.",
        }
    required = ("concurrent_input_stream", "concurrent_output_stream")
    missing = [name for name in required if evidence.get(name) is not True]
    if missing:
        return {"full_duplex": False, "reason": "Concurrent input and output were not both demonstrated.", "missing": missing}
    return {"full_duplex": True, "reason": "Evidence records concurrent input and output streams."}
