"""Overlap and backchannel interval checks against a manifest entry."""

from __future__ import annotations


def interval_duration(segments: list[dict]) -> float:
    total = 0.0
    for segment in segments:
        total += float(segment["end"]) - float(segment["start"])
    return total


def overlaps_exist(segments: list[dict]) -> bool:
    return any(float(segment["end"]) > float(segment["start"]) for segment in segments)
