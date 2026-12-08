import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import (  # noqa: E402
    EXPECTED_PARAMETERS,
    MAX_CONTEXT,
    MD005_MACS_PER_SECOND,
    DialogueD1,
    theoretical_macs,
)


def _ids(frame: int, silence: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if silence:
        user = torch.zeros(1, 8, dtype=torch.long)
    else:
        user = (torch.arange(8) + frame * 8) % 1024
        user = user.view(1, 8)
    companion = (torch.arange(8) * 13 + frame) % 1024
    companion = companion.view(1, 8)
    language = torch.tensor([frame % 4], dtype=torch.long)
    return user, companion, language


class DialogueD1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DialogueD1()
        cls.model.reset_deterministic()
        cls.model.eval()

    def setUp(self):
        self.model.reset_state()

    def test_parameter_count_matches_md005(self):
        parts = self.model.parameter_breakdown()
        self.assertEqual(parts["total"], EXPECTED_PARAMETERS)
        self.assertEqual(sum(param.numel() for param in self.model.parameters()), EXPECTED_PARAMETERS)
        self.assertEqual(parts["temporal_stack"], 23_601_152)
        self.assertEqual(parts["temporal_acoustic"], 524_288)
        self.assertEqual(parts["depth_stack"], 1_573_888)
        self.assertEqual(parts["depth_acoustic_tied_output"], 262_144)
        self.assertEqual(parts["depth_projection"], 131_072)
        accounted = (
            parts["temporal_stack"]
            + parts["temporal_acoustic"]
            + parts["depth_stack"]
            + parts["depth_acoustic_tied_output"]
            + parts["depth_projection"]
        )
        self.assertEqual(parts["total"] - accounted, 22_272)
        self.assertFalse(any(param.requires_grad and param.grad is not None for param in self.model.parameters()))

    def test_attention_macs_count_every_layer(self):
        context = 600
        width, temporal_layers, kv, ff = 512, 8, 256, 1408
        per_layer = 2 * width * context
        fixed = theoretical_macs(context, "fixed8")
        self.assertEqual(fixed["temporal_attention"], temporal_layers * per_layer)
        depth_width, depth_layers, depth_kv, depth_ff, steps = 256, 2, 128, 768, 8
        self.assertEqual(fixed["depth_attention"], depth_layers * steps * (2 * depth_width * steps))
        causal = theoretical_macs(context, "causal")
        self.assertEqual(
            causal["depth_attention"],
            depth_layers * (2 * depth_width * sum(range(1, steps + 1))),
        )
        temporal_linear = temporal_layers * (2 * width * width + 2 * width * kv + 3 * width * ff)
        temporal_linear += width * 2 + width * 2 + width * 4 + width * depth_width
        depth_linear = steps * depth_layers * (
            2 * depth_width * depth_width + 2 * depth_width * depth_kv + 3 * depth_width * depth_ff
        )
        self.assertEqual(fixed["temporal_linear"], temporal_linear)
        self.assertEqual(fixed["depth_linear"], depth_linear)
        self.assertEqual(causal["temporal_linear"], temporal_linear)
        self.assertEqual(causal["depth_linear"], depth_linear)
        self.assertEqual(
            fixed["frame"],
            fixed["temporal_linear"] + fixed["temporal_attention"] + fixed["depth_linear"] + fixed["depth_attention"],
        )
        self.assertEqual(fixed["per_second_at_75hz"], fixed["frame"] * 75)
        self.assertEqual(causal["per_second_at_75hz"], causal["frame"] * 75)
        self.assertEqual(fixed["temporal_attention"], 8 * causal["temporal_attention"] // 8)
        old_frame = (
            temporal_linear
            + per_layer
            + depth_linear
            + steps * (2 * depth_width * steps)
        )
        self.assertEqual(old_frame * 75, MD005_MACS_PER_SECOND)
        self.assertEqual(fixed["per_second_at_75hz"] - MD005_MACS_PER_SECOND, (fixed["frame"] - old_frame) * 75)
        self.assertEqual(fixed["frame"] - causal["frame"], fixed["depth_attention"] - causal["depth_attention"])
        self.assertEqual(theoretical_macs(1)["temporal_attention"] * 1200, theoretical_macs(1200)["temporal_attention"])
        self.assertEqual(theoretical_macs(1200)["temporal_attention"], 8 * 2 * width * 1200)

    def test_one_frame_shapes_and_eight_codebook_steps(self):
        user, companion, language = _ids(0)
        result = self.model.step(user, companion, language)
        self.assertEqual(tuple(result.hidden.shape), (1, 512))
        self.assertEqual(tuple(result.codes.shape), (1, 8))
        self.assertEqual(tuple(result.user_activity.shape), (1, 2))
        self.assertEqual(tuple(result.companion_activity.shape), (1, 2))
        self.assertEqual(tuple(result.turn_mode.shape), (1, 4))
        self.assertTrue(torch.all((result.codes >= 0) & (result.codes < 1024)))
        self.assertEqual(result.frame_index, 0)
        self.assertEqual(result.cache_frames, 1)

    def test_silence_on_one_stream_still_shares_the_frame_index(self):
        user, companion, language = _ids(1, silence=True)
        self.assertTrue(torch.all(user == 0))
        self.assertTrue(torch.any(companion != 0))
        result = self.model.step(user, companion, language)
        self.assertEqual(result.cache_frames, 1)
        self.assertEqual(result.frame_index, 0)
        self.assertEqual(result.codes.shape[-1], 8)

    def test_both_streams_active_at_one_frame_index(self):
        user, companion, language = _ids(4)
        self.assertTrue(torch.any(user != companion))
        result = self.model.step(user, companion, language)
        self.assertEqual(result.cache_frames, 1)
        self.assertEqual(self.model.cache[0]["k"].shape[1], 4)
        self.assertEqual(self.model.cache[0]["k"].shape[-1], 64)

    def test_kv_cache_grows_then_stops_at_the_context_limit(self):
        self.assertEqual(MAX_CONTEXT, 1_200)
        for frame in range(3):
            result = self.model.step(*_ids(frame))
            self.assertEqual(result.cache_frames, frame + 1)
        limited = DialogueD1(max_context=3)
        limited.reset_deterministic()
        limited.eval()
        try:
            for frame in range(6):
                result = limited.step(*_ids(frame))
            self.assertEqual(result.cache_frames, 3)
            self.assertEqual(limited.cache_frames(), 3)
            self.assertLessEqual(limited.cache[0]["k"].shape[2], 3)
        finally:
            del limited

    def test_forward_is_deterministic_and_finite(self):
        first = DialogueD1()
        second = DialogueD1()
        try:
            first.reset_deterministic()
            second.reset_deterministic()
            first.eval()
            second.eval()
            ids = _ids(2)
            left = first.step(*ids)
            right = second.step(*ids)
            self.assertTrue(torch.equal(left.codes, right.codes))
            self.assertTrue(torch.equal(left.hidden, right.hidden))
            values = (left.hidden, left.user_activity, left.companion_activity, left.turn_mode)
            self.assertTrue(all(torch.isfinite(value).all() for value in values))
        finally:
            del first, second


if __name__ == "__main__":
    unittest.main()
