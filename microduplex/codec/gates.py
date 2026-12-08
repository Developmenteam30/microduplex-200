"""MD-003 pass/fail gates.

A falling reconstruction loss is not a pass. Human listening has to be present
and marked passed before a codec can be frozen.
"""

from __future__ import annotations


REQUIRED_LANGUAGES = ("hindi", "english", "hinglish")


def evaluate_gates(report: dict) -> dict:
    reasons = []
    if report.get("sample_rate") != 24000:
        reasons.append("sample_rate")
    if report.get("frame_rate") != 12.5:
        reasons.append("frame_rate")
    if report.get("encoder_causal") is not True:
        reasons.append("encoder_causal")
    if report.get("decoder_streaming") is not True:
        reasons.append("decoder_streaming")
    if report.get("encoder_params", 10**18) > report.get("encoder_cap", 0):
        reasons.append("encoder_params")
    if report.get("decoder_params", 10**18) > report.get("decoder_cap", 0):
        reasons.append("decoder_params")
    languages = set(report.get("languages_evaluated") or [])
    if not set(REQUIRED_LANGUAGES).issubset(languages):
        reasons.append("languages")
    if report.get("human_listening_passed") is not True:
        reasons.append("human_listening")
    if report.get("content_preserved") is not True:
        reasons.append("content")
    if not isinstance(report.get("exported_checkpoint_bytes"), int):
        reasons.append("measured_checkpoint_size")
    if report.get("network_used_at_inference") is not False:
        reasons.append("offline")
    loss_only = report.get("training_loss_decreased") is True and report.get("human_listening_passed") is not True
    return {
        "passed": not reasons,
        "failed_gates": reasons,
        "loss_decrease_is_sufficient": False,
        "rejected_because_loss_only": loss_only,
    }
