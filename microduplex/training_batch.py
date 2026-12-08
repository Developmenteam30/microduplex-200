"""Pad a synthetic batch. A missing label stays missing and is not stored as class 0."""

from __future__ import annotations

import torch

LABELS = (
    "user_activity",
    "companion_activity",
    "turn",
    "overlap",
    "interruption",
    "backchannel",
)


def collate(examples: list[dict]) -> dict:
    if not examples:
        raise ValueError("empty batch")
    width = max(int(item["user_tokens"].shape[0]) for item in examples)
    batch = len(examples)
    user = torch.zeros(batch, width, 8, dtype=torch.long)
    companion = torch.zeros(batch, width, 8, dtype=torch.long)
    frame_mask = torch.zeros(batch, width, dtype=torch.bool)
    labels = {name: [] for name in LABELS}
    present = {name: [] for name in LABELS}
    for index, item in enumerate(examples):
        length = int(item["user_tokens"].shape[0])
        if tuple(item["user_tokens"].shape) != tuple(item["companion_tokens"].shape):
            raise ValueError("user and companion token lengths differ")
        user[index, :length] = item["user_tokens"]
        companion[index, :length] = item["companion_tokens"]
        frame_mask[index, :length] = True
        for name in LABELS:
            value = item.get(name)
            if value is None:
                labels[name].append(None)
                present[name].append(False)
            else:
                labels[name].append(value)
                present[name].append(True)
    packed = {}
    for name in LABELS:
        if not any(present[name]):
            packed[name] = None
            packed[f"{name}_mask"] = None
            continue
        target = torch.full((batch, width), -1, dtype=torch.long)
        mask = torch.zeros(batch, width, dtype=torch.bool)
        for index, value in enumerate(labels[name]):
            if value is None:
                continue
            length = int(value.shape[0])
            target[index, :length] = value
            mask[index, :length] = True
        packed[name] = target
        packed[f"{name}_mask"] = mask & frame_mask
    return {
        "user_tokens": user,
        "companion_tokens": companion,
        "frame_mask": frame_mask,
        "real_conversation": False,
        **packed,
    }
