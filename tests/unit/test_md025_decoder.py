"""MD-025 decoder scheduling checks. Frozen assets stay unread-only."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from microduplex.live_pipeline import load_frozen_codec
from microduplex.md020_candidate import UntrainedCandidate
from microduplex.md020_session import PrototypeSession
from microduplex.md020_ui import page
from microduplex.md023_integrity import frozen_report, package_report, weight_fingerprint
from microduplex.md023_pipeline import NeuralStream
from microduplex.md023_tokens import DropQueue
from microduplex.md024_quantum import deterministic_audio
from microduplex.md025_decoder import (
    SCHEDULES,
    batch_equivalence,
    probe_independent_shell,
    probe_same_module_concurrency,
    profile_decode_frame,
    tied_decoder_shell,
    weights_are_shared,
)
from microduplex.project_gate import project_status
from microduplex.training_gate import evaluate

ROOT = Path(__file__).resolve().parents[2]


class DecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec = load_frozen_codec()
        cls.candidate = UntrainedCandidate()
        cls.fingerprint = weight_fingerprint(cls.candidate.model)

    def test_stage_profile_separates_neural_work(self):
        from microduplex.live_pipeline import StreamingDecoder

        report = profile_decode_frame(StreamingDecoder(self.codec), torch.zeros(8, dtype=torch.long))
        self.assertEqual(report["samples"], 320)
        self.assertGreater(report["neural_decode_ms"], report["tensor_conversion_ms"])
        self.assertEqual(report["lock_wait_ms"], 0.0)
        self.assertGreaterEqual(report["output_conversion_ms"], 0.0)

    def test_batch_matches_sequential_frames(self):
        report = batch_equivalence(self.codec, 4)
        self.assertEqual(report["sequential_samples"], 4 * 320)
        self.assertEqual(report["batched_samples"], 4 * 320)
        self.assertFalse(report["equivalent"])
        self.assertGreater(report["max_abs"], 1e-3)

    def test_independent_shell_shares_storage_and_matches(self):
        shell = tied_decoder_shell(self.codec)
        self.assertTrue(weights_are_shared(self.codec, shell))
        report = probe_independent_shell(self.codec, 8)
        self.assertTrue(report["weights_shared"])
        self.assertFalse(report["package_duplicated"])
        self.assertTrue(report["weights_unchanged"])
        self.assertTrue(report["safe"], report)

    def test_same_module_overlap_is_reported(self):
        report = probe_same_module_concurrency(self.codec, 8)
        self.assertIn("safe", report)
        self.assertIn("max_abs", report)
        self.assertIn(report["completed"], (True, False))

    def test_separate_locks_and_backpressure(self):
        stream = NeuralStream(self.candidate, device=None, max_context=32, infer_limit=8, decode_limit=8, play_limit=8)
        stream.schedule = "separate_locks"
        stream.load_codec(self.codec)
        self.assertIsNot(stream.encode_lock, stream.decode_lock)
        stream.playback_enabled = True
        stream.energy_barge_in = False
        stream.start()
        stream.push_samples(deterministic_audio(16), time_perf())
        stream.flush_partial = True
        self.assertTrue(stream.wait_until_idle(20.0))
        snap = stream.snapshot()
        stream.stop()
        self.assertGreater(snap["played"], 0)
        self.assertEqual(snap["duplicate_played"], 0)
        self.assertEqual(snap["non_hop_audio"], 0)
        self.assertLessEqual(snap["queue_depths"]["frames"], snap["queue_limits"]["frames"])
        queue = DropQueue(1)
        self.assertTrue(queue.put("frame"))
        self.assertFalse(queue.put("overflow"))
        self.assertEqual(queue.dropped, 1)
        self.assertEqual(queue.depth(), 1)

    def test_interruption_rejects_stale_generation(self):
        stream = NeuralStream(self.candidate, device=None, max_context=32, infer_limit=8, decode_limit=8, play_limit=8)
        stream.schedule = "independent_decoder"
        stream.load_codec(self.codec)
        stream.playback_enabled = True
        stream.start()
        stream.push_samples(deterministic_audio(24), time_perf())
        cancel = stream.request_cancel()
        stream.push_samples(deterministic_audio(8), time_perf())
        stream.flush_partial = True
        stream.wait_until_idle(20.0)
        snap = stream.snapshot()
        stream.stop()
        self.assertGreaterEqual(cancel["generation"], 1)
        self.assertEqual(snap["generation"], cancel["generation"])
        self.assertEqual(snap["schedule"], "independent_decoder")

    def test_decoder_reset_recovers_a_frame(self):
        from microduplex.live_pipeline import StreamingDecoder

        decoder = StreamingDecoder(self.codec)
        audio = np.asarray(decoder.decode_frame(torch.zeros(8, dtype=torch.long)))
        self.assertEqual(audio.size, 320)
        decoder.session.reset()
        again = np.asarray(decoder.decode_frame(torch.arange(8)))
        self.assertEqual(again.size, 320)

    def test_assets_package_governance_and_page(self):
        report = frozen_report()
        self.assertTrue(report["checkpoint_unchanged"])
        self.assertTrue(report["adapter_unchanged"])
        self.assertTrue(report["dialogue_d1_unchanged"])
        self.assertTrue(report["configuration_unchanged"])
        package = package_report(self.candidate.model)
        self.assertEqual(package["total_bytes"], 109_102_409)
        self.assertEqual(package["remaining_bytes"], 90_897_591)
        self.assertEqual(weight_fingerprint(self.candidate.model), self.fingerprint)
        self.assertEqual(self.candidate.optimizer_steps, 0)
        status = project_status()
        gate = evaluate(ROOT)
        self.assertEqual(status["status"], "PROJECT_ACTIVE")
        self.assertFalse(status["project_hold"])
        self.assertTrue(status["training_blocked"])
        self.assertFalse(gate["training_authorized"])
        body = page(PrototypeSession().diagnostics())
        self.assertIn("UNTRAINED EXPERIMENTAL MODEL — NOT A CONVERSATIONAL AI", body)
        self.assertNotIn("production-ready", body.lower())
        for name in SCHEDULES:
            self.assertIn(f'value="{name}"', body)
        self.candidate.model.set_max_context(1200)


def time_perf() -> float:
    import time

    return time.perf_counter()


if __name__ == "__main__":
    unittest.main()
