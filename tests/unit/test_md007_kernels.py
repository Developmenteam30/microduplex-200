import hashlib
import inspect
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, DialogueD1, GroupedAttention  # noqa: E402
from microduplex.dialogue_d1 import apply_rope  # noqa: E402
from microduplex.md007_kernels import (  # noqa: E402
    EQUIV_ATOL,
    EQUIV_RTOL,
    MODES,
    apply_cached_rope,
    cache_from_baseline,
    clone_dict_cache,
    compare_step,
    count_aten_ops,
    initial_cache,
    memory_motion_bytes,
    mix_grouped,
    mix_repeated,
    op_total,
    rms_fp32,
    rope_tables,
    step_variant,
)

ADAPTER = ROOT / "microduplex" / "encodec_stream.py"
EXPECTED_ADAPTER = "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953"


def _ids(frame: int):
    user = ((torch.arange(8) + frame * 8) % 1024).view(1, 8)
    companion = ((torch.arange(8) * 13 + frame) % 1024).view(1, 8)
    language = torch.tensor([frame % 4], dtype=torch.long)
    return user, companion, language


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


class Md007KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = DialogueD1()
        cls.model.reset_deterministic()
        cls.model.eval()

    def setUp(self):
        self.model.reset_state()
        self.model.set_max_context(8)

    def test_parameter_count_and_baseline_source_stay_put(self):
        self.assertEqual(sum(param.numel() for param in self.model.parameters()), EXPECTED_PARAMETERS)
        source = inspect.getsource(GroupedAttention.forward)
        self.assertIn("repeat_interleave", source)
        self.assertIn("torch.cat", source)
        self.assertEqual(_sha256(ADAPTER), EXPECTED_ADAPTER)

    def test_memory_motion_bytes_match_the_cache_shape(self):
        motion = memory_motion_bytes(600)
        self.assertEqual(motion["temporal_cache_and_cat_bytes"], 9_830_400)
        self.assertEqual(motion["temporal_gqa_repeat_bytes"], 19_660_800)
        self.assertLess(motion["depth_gqa_repeat_bytes_summed_over_steps"], 200_000)

    def test_cached_rope_and_fp32_norm_match(self):
        q = torch.randn(1, 8, 1, 64)
        positions = torch.tensor([600], dtype=torch.long)
        cos, sin = rope_tables().for_frame(600)
        cached = apply_cached_rope(q, cos, sin)
        reference = apply_rope(q, positions)
        self.assertEqual(float((cached - reference).abs().max()), 0.0)
        depth_cos, depth_sin = rope_tables().depth[3]
        depth_cached = apply_cached_rope(q, depth_cos, depth_sin)
        depth_reference = apply_rope(q, torch.tensor([3], dtype=torch.long))
        self.assertEqual(float((depth_cached - depth_reference).abs().max()), 0.0)
        block = self.model.temporal[0]
        x = torch.randn(1, 1, 512)
        self.assertTrue(torch.equal(rms_fp32(block.norm1, x), block.norm1(x)))

    def test_grouped_mix_matches_repeat_at_long_context(self):
        attn = self.model.temporal[0].attn
        for length in (1, 600, 1200):
            q = torch.randn(1, attn.heads, 1, attn.head_dim)
            k = torch.randn(1, attn.kv_heads, length, attn.head_dim)
            v = torch.randn(1, attn.kv_heads, length, attn.head_dim)
            repeated = mix_repeated(q, k, v, attn, None, "temporal")
            grouped = mix_grouped(q, k, v, attn, None, "temporal")
            self.assertTrue(torch.allclose(grouped, repeated, atol=EQUIV_ATOL, rtol=EQUIV_RTOL))
            self.assertLessEqual(float((grouped - repeated).abs().max()), EQUIV_ATOL)

    def test_variants_match_baseline_across_a_trim(self):
        frames = 10
        self.model.set_max_context(4)
        reference = [self.model.step(*_ids(frame)) for frame in range(frames)]
        before = sum(param.numel() for param in self.model.parameters())
        for mode in MODES:
            self.model.reset_state()
            cache = initial_cache(self.model, mode, 4)
            for frame in range(frames):
                got, cache, _ = step_variant(self.model, *_ids(frame), cache, frame, mode)
                report = compare_step(reference[frame], got)
                self.assertTrue(report["codes_equal"], mode)
                self.assertTrue(report["within_tolerance"], f"{mode} {report}")
                self.assertEqual(got.cache_frames, min(frame + 1, 4))
        self.assertEqual(before, EXPECTED_PARAMETERS)
        self.assertEqual(sum(param.numel() for param in self.model.parameters()), EXPECTED_PARAMETERS)

    def test_profiled_repeat_matches_and_combined_skips_the_repeat(self):
        self.model.set_max_context(6)
        for frame in range(3):
            self.model.step(*_ids(frame))
        snap = clone_dict_cache(self.model.cache)
        index = self.model.frame_index
        self.model.cache = clone_dict_cache(snap)
        self.model.frame_index = index
        reference = self.model.step(*_ids(index))
        profiled, _, timings = step_variant(
            self.model, *_ids(index), clone_dict_cache(snap), index, "repeat", profile=True
        )
        report = compare_step(reference, profiled)
        self.assertTrue(report["codes_equal"])
        self.assertEqual(report["max_abs_hidden"], 0.0)
        self.assertGreater(timings["temporal_gqa_repeat"], 0.0)
        self.assertGreater(timings["depth_attn_qkv"], 0.0)

        def baseline_once():
            self.model.cache = clone_dict_cache(snap)
            self.model.frame_index = index
            self.model.step(*_ids(index))

        def combined_once():
            cache = cache_from_baseline(snap, "combined", 6)
            step_variant(self.model, *_ids(index), cache, index, "combined")

        baseline_ops = count_aten_ops(baseline_once)
        combined_ops = count_aten_ops(combined_once)
        self.assertGreater(op_total(baseline_ops, "repeat_interleave"), 0)
        self.assertEqual(op_total(combined_ops, "repeat_interleave"), 0)
        self.assertLess(op_total(combined_ops, "cat"), op_total(baseline_ops, "cat"))


if __name__ == "__main__":
    unittest.main()
