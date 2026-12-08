"""MD-024 checks. These do not train Candidate C and do not rewrite MD-023 results."""

from __future__ import annotations

import time
import unittest
from pathlib import Path

import torch

from microduplex.mac_audio import account_consumed
from microduplex.md020_candidate import UntrainedCandidate
from microduplex.md020_session import PrototypeSession
from microduplex.md020_ui import page
from microduplex.md023_infer import BlockCacheStep
from microduplex.md023_integrity import frozen_report, package_report, weight_fingerprint
from microduplex.md023_pipeline import NeuralStream, counter_delta, interruption_decision, read_device_counters
from microduplex.md023_tokens import DropQueue, validate_input_frame
from microduplex.md024_quantum import QUANTA, event_order, sliding_cache_report
from microduplex.project_gate import project_status
from microduplex.training_gate import evaluate

ROOT = Path(__file__).resolve().parents[2]


class _Counters:
    def __init__(self):
        self.output_underruns = 0
        self.output_callbacks = 0
        self.input_callbacks = 0
        self.dropped_input_chunks = 0
        self.dropped_output_chunks = 0
        self.late_output_callbacks = 0


class QuantumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.candidate = UntrainedCandidate()
        cls.fingerprint = weight_fingerprint(cls.candidate.model)

    def test_input_shape_is_exact_eight(self):
        valid = torch.arange(8)
        self.assertTrue(validate_input_frame(valid)["ok"])
        self.assertEqual(validate_input_frame(valid)["issues"], [])
        rejected = {
            "2x4": torch.arange(8).reshape(2, 4),
            "1x8": torch.arange(8).reshape(1, 8),
            "8x1": torch.arange(8).reshape(8, 1),
            "short": torch.arange(7),
            "float": torch.zeros(8),
            "negative": torch.tensor([-1, 0, 0, 0, 0, 0, 0, 0]),
            "vocab": torch.tensor([1024, 0, 0, 0, 0, 0, 0, 0]),
            "nan": torch.tensor([float("nan")] * 8),
        }
        for name, tensor in rejected.items():
            verdict = validate_input_frame(tensor)
            self.assertFalse(verdict["ok"], name)
        step = BlockCacheStep(self.candidate.model, 8, 0)
        with self.assertRaises(ValueError):
            step.step(torch.arange(8).reshape(2, 4))
        self.candidate.model.set_max_context(1200)

    def test_counter_snapshot_is_one_boundary(self):
        device = _Counters()
        device.output_underruns = 10
        start = read_device_counters(device, "after_reset_before_window")
        device.output_underruns = 14
        end = read_device_counters(device, "pipeline_snapshot")
        later = read_device_counters(device, "after_stream_stop")
        device.output_underruns = 19
        shutdown = read_device_counters(device, "after_stream_stop")
        window = {row["name"]: row for row in counter_delta(start, end)}
        tail = {row["name"]: row for row in counter_delta(end, shutdown)}
        self.assertEqual(window["output_underruns"]["start"], 10)
        self.assertEqual(window["output_underruns"]["end"], 14)
        self.assertEqual(window["output_underruns"]["delta"], 4)
        self.assertEqual(window["output_underruns"]["source"], "MacAudioDevice.output_underruns")
        self.assertEqual(window["output_underruns"]["start_boundary"], "after_reset_before_window")
        self.assertEqual(window["output_underruns"]["end_boundary"], "pipeline_snapshot")
        self.assertNotEqual(end["wall_utc"], "")
        self.assertEqual(later["counters"][0]["value"], 14)
        self.assertEqual(tail["output_underruns"]["delta"], 5)

    def test_timestamp_order_and_callback_pairing(self):
        ordered = {
            "input_capture": 1.0,
            "input_frame_ready": 1.1,
            "encode_complete": 1.2,
            "inference_complete": 1.3,
            "decode_complete": 1.4,
            "playback_ring_enqueue": 1.5,
        }
        self.assertTrue(event_order(ordered)["ok"])
        swapped = dict(ordered)
        swapped["decode_complete"] = 1.0
        self.assertFalse(event_order(swapped)["ok"])
        pending = __import__("collections").deque([(320, 10.0), (320, 10.5)])
        delays = []
        account_consumed(pending, 320, 10.2, delays)
        self.assertEqual(len(delays), 1)
        self.assertAlmostEqual(delays[0], 200.0)
        self.assertEqual(len(pending), 1)
        account_consumed(pending, 0, 11.0, delays)
        self.assertEqual(len(delays), 1)

    def test_echo_cases_do_not_claim_cancellation(self):
        threshold = 0.2
        cases = [
            ("silence", True, 0.0, False),
            ("echo", True, 0.05, False),
            ("noise", True, 0.08, False),
            ("user", True, 0.55, True),
            ("after_stop", False, 0.55, False),
            ("disabled", True, 0.55, False),
        ]
        for name, playing, peak, expected in cases:
            decision = interruption_decision(enabled=name != "disabled", playing=playing, peak=peak, threshold=threshold)
            self.assertEqual(decision["interrupt"], expected, name)
        again = interruption_decision(enabled=True, playing=True, peak=0.55, threshold=threshold)
        self.assertTrue(again["interrupt"])
        self.assertEqual(again["reason"], "amplitude_threshold")
        self.assertFalse(interruption_decision(enabled=True, playing=True, peak=float("nan"), threshold=threshold)["interrupt"])

    def test_cache_slides_at_small_and_declared_contexts(self):
        small = sliding_cache_report(self.candidate.model, 8, 40, [8, 9, 16, 24, 32, 40])
        self.assertLess(small["replay_max_abs"], 1e-4)
        self.assertTrue(small["token_agreement"])
        self.assertTrue(any(row["evicted"] for row in small["checkpoints"]))
        slid = next(row for row in small["checkpoints"] if row["frames_processed"] == 9)
        self.assertEqual(slid["oldest_retained_position"], 1)
        self.assertEqual(slid["newest_position"], 8)
        self.assertEqual(slid["cache_frames"], 8)
        self.assertEqual(slid["cache_positions"], "1..8")
        self.assertEqual(slid["sequence_forward_positions"], "0..window-1")
        fresh = next(row for row in small["checkpoints"] if row["frames_processed"] == 8)
        self.assertLess(fresh["sequence_forward_max_abs"], 1e-4)
        self.assertFalse(small["sequence_forward_is_sliding_reference"])
        for limit, total, points in ((150, 151, [150, 151]), (600, 601, [600, 601]), (1200, 1201, [1200, 1201])):
            report = sliding_cache_report(self.candidate.model, limit, total, points)
            self.assertLess(report["replay_max_abs"], 1e-4, limit)
            self.assertTrue(report["token_agreement"], limit)
            self.assertEqual(report["checkpoints"][-1]["cache_frames"], limit)
            self.assertTrue(report["checkpoints"][-1]["evicted"])
            self.assertFalse(report["sequence_forward_is_sliding_reference"])
        self.assertEqual(self.candidate.model.max_context, 1200)

    def test_quanta_keep_frame_order_and_bounds(self):
        from microduplex.live_pipeline import load_frozen_codec
        from microduplex.md024_quantum import deterministic_audio

        codec = load_frozen_codec()
        for quantum in QUANTA:
            stream = NeuralStream(self.candidate, device=None, max_context=32, infer_limit=32, decode_limit=32, play_limit=32)
            stream.load_codec(codec)
            stream.exchange_frames = quantum
            stream.playback_enabled = True
            stream.energy_barge_in = False
            stream.start()
            stream.push_samples(deterministic_audio(16), time.perf_counter())
            stream.flush_partial = True
            self.assertTrue(stream.wait_until_idle(30.0), quantum)
            snap = stream.snapshot()
            stream.stop()
            self.assertGreater(snap["played"], 0, quantum)
            self.assertEqual(snap["duplicate_played"], 0, quantum)
            self.assertEqual(snap["missing_frame_gaps"], 0, quantum)
            self.assertEqual(snap["non_hop_audio"], 0, quantum)
            self.assertLessEqual(snap["queue_depths"]["frames"], snap["queue_limits"]["frames"])
            self.assertTrue(event_order(snap["last_frame_events"])["ok"], quantum)
            self.assertIn("input_to_playback_ring_enqueue_ms", snap["latency"])
            self.assertNotIn("input_to_speaker", snap["latency"])
            self.assertIsNone(snap["acoustic_output_latency_ms"])
            self.assertIsNone(snap["acoustic_interruption_tail_ms"])
        self.candidate.model.set_max_context(1200)

    def test_queue_stays_bounded_when_full(self):
        queue = DropQueue(2)
        self.assertTrue(queue.put(1))
        self.assertTrue(queue.put(2))
        self.assertFalse(queue.put(3))
        self.assertEqual(queue.depth(), 2)
        self.assertEqual(queue.dropped, 1)

    def test_assets_package_and_governance_stay_frozen(self):
        report = frozen_report()
        self.assertTrue(report["dialogue_d1_unchanged"])
        self.assertTrue(report["adapter_unchanged"])
        self.assertTrue(report["checkpoint_unchanged"])
        self.assertTrue(report["configuration_unchanged"])
        package = package_report(self.candidate.model)
        self.assertEqual(package["total_bytes"], 109_102_409)
        self.assertEqual(package["limit_bytes"], 200_000_000)
        self.assertEqual(package["remaining_bytes"], 90_897_591)
        self.assertLess(package["total_bytes"], package["limit_bytes"])
        self.assertEqual(self.candidate.parameters, 3_982_720)
        self.assertEqual(self.candidate.optimizer_steps, 0)
        self.assertEqual(weight_fingerprint(self.candidate.model), self.fingerprint)
        status = project_status()
        gate = evaluate(ROOT)
        self.assertEqual(status["status"], "PROJECT_ACTIVE")
        self.assertFalse(status["project_hold"])
        self.assertTrue(status["training_blocked"])
        self.assertFalse(status["training_allowed"])
        self.assertFalse(gate["training_authorized"])
        self.assertFalse(status["recruitment_allowed"])
        self.assertFalse(status["external_dataset_downloads_enabled"])
        body = page(PrototypeSession().diagnostics())
        self.assertIn("UNTRAINED EXPERIMENTAL MODEL — NOT A CONVERSATIONAL AI", body)
        self.assertIn("untrained", body)
        self.assertNotIn("production-ready", body.lower())
        for quantum in QUANTA:
            self.assertIn(f'value="{quantum}"', body)


if __name__ == "__main__":
    unittest.main()
