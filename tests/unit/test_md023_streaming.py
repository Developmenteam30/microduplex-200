"""MD-023 streaming checks. The microphone is not opened."""

import inspect
import queue
import threading
import time
import unittest

import numpy as np
import torch

from microduplex.mac_audio import HOP, MacAudioDevice, CapturedChunk
from microduplex.md011_experimental import package_bytes, weight_bytes
from microduplex.md020_candidate import UntrainedCandidate
from microduplex.md020_session import PrototypeSession
from microduplex.md020_ui import page
from microduplex.md023_infer import BlockCacheStep, cache_matches_sequence, whole_sequence
from microduplex.md023_integrity import EXPECTED, frozen_report, package_report, weight_fingerprint
from microduplex.md023_pipeline import NeuralStream
from microduplex.md023_tokens import DropQueue, HopFramer, frame_order_ok, validate_input_frame, validate_output_tokens, validate_sequence
from microduplex.project_gate import project_status
from microduplex.training_gate import evaluate

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


class MemoryDevice:
    def __init__(self):
        self.started = True
        self.device_rate = 24000
        self.output_underruns = 0
        self.dropped_input_chunks = 0
        self.written = []
        self.interrupts = 0
        self._chunks = queue.Queue()

    def add(self, samples):
        self._chunks.put(CapturedChunk(np.asarray(samples, dtype=np.float32), None, None, time.perf_counter(), 0))

    def read(self, timeout):
        try:
            return self._chunks.get(timeout=timeout)
        except queue.Empty:
            return None

    def write(self, samples):
        self.written.append(np.asarray(samples, dtype=np.float32).copy())
        return True

    def interrupt_output(self):
        self.interrupts += 1
        self.written.clear()
        return {"application_ms": 0.02, "hardware_ms": 0.0, "acoustic_ms": None}

    def drop_output(self):
        count = len(self.written)
        self.written.clear()
        return count

    def input_depth(self):
        return self._chunks.qsize()

    def output_depth(self):
        return len(self.written)


class FakeDecoder:
    def __init__(self):
        self.calls = 0
        self.session = self

    def reset(self):
        return None

    def decode_frame(self, codes):
        tensor = torch.as_tensor(codes).reshape(-1)
        if int(tensor.numel()) != 8 or int(tensor.min()) < 0 or int(tensor.max()) >= 1024:
            raise RuntimeError("malformed tokens reached the decoder")
        self.calls += 1
        return np.full(HOP, 0.01, dtype=np.float32)


class Md023StreamingTests(unittest.TestCase):
    def test_frames_keep_a_partial_hop_and_order(self):
        framer = HopFramer()
        audio = np.arange(700, dtype=np.float32)
        frames = framer.push(audio)
        self.assertEqual(len(frames), 2)
        self.assertEqual(int(frames[0][0]), 0)
        self.assertEqual(int(frames[1][0]), 320)
        self.assertEqual(framer.pending_samples(), 60)
        more = framer.push(np.arange(700, 700 + 260, dtype=np.float32))
        self.assertEqual(len(more), 1)
        self.assertEqual(int(more[0][0]), 640)
        self.assertTrue(frame_order_ok([0, 1, 2])["ok"])
        self.assertFalse(frame_order_ok([0, 2])["ok"])

    def test_token_shape_range_and_codebooks(self):
        good = torch.arange(8)
        self.assertTrue(validate_input_frame(good)["ok"])
        self.assertTrue(validate_output_tokens(good)["ok"])
        self.assertFalse(validate_input_frame(torch.arange(7))["ok"])
        self.assertFalse(validate_output_tokens(torch.tensor([1024, 0, 0, 0, 0, 0, 0, 0]))["ok"])
        self.assertFalse(validate_output_tokens(torch.tensor([-1, 0, 0, 0, 0, 0, 0, 0]))["ok"])
        self.assertFalse(validate_input_frame(torch.zeros(8))["ok"])
        self.assertFalse(validate_input_frame(torch.zeros(2, 4, dtype=torch.long))["ok"])
        self.assertFalse(validate_input_frame(torch.zeros(1, 8, dtype=torch.long))["ok"])
        self.assertFalse(validate_input_frame(torch.zeros(8, 1, dtype=torch.long))["ok"])
        self.assertFalse(validate_input_frame(torch.tensor([float("nan")] * 8))["ok"])
        sequence = validate_sequence(torch.zeros(1, 4, 8, dtype=torch.long))
        self.assertTrue(sequence["ok"])
        self.assertEqual(sequence["codebooks"], 8)
        self.assertFalse(validate_sequence(torch.zeros(1, 4, 7, dtype=torch.long))["ok"])

    def test_queue_backpressure_and_context_cache(self):
        drops = DropQueue(1)
        self.assertTrue(drops.put("a"))
        self.assertFalse(drops.put("b"))
        self.assertEqual(drops.dropped, 1)
        self.assertEqual(drops.depth(), 1)
        model = UntrainedCandidate().model
        before = model.parameter_count()
        step = BlockCacheStep(model, 3, 0)
        for _ in range(4):
            result = step.step(torch.zeros(8, dtype=torch.long))
        self.assertEqual(result["cache_frames"], 3)
        self.assertEqual(result["codes"].shape, (8,))
        self.assertGreaterEqual(int(result["codes"].min()), 0)
        self.assertLess(int(result["codes"].max()), 1024)
        self.assertFalse(result["recomputes_full_window"])
        self.assertTrue(result["incremental"])
        self.assertFalse(result["natural_speech"])
        step.reset()
        self.assertEqual(step.state.cache_frames(), 0)
        self.assertEqual(step.state.frame_index, 0)
        model.set_max_context(1200)
        self.assertEqual(model.parameter_count(), before)

    def test_cache_matches_whole_sequence_on_a_fresh_prefix(self):
        model = UntrainedCandidate().model
        report = cache_matches_sequence(model, frames=4, max_context=32)
        model.set_max_context(1200)
        self.assertTrue(report["matches"], report)
        window = whole_sequence(model, 2)
        self.assertFalse(window["incremental"])
        self.assertEqual(window["codebooks"], 8)
        self.assertTrue(window["output_in_range"])

    def test_cancellation_rejects_stale_output_and_capture_continues(self):
        candidate = UntrainedCandidate()
        device = MemoryDevice()
        stream = NeuralStream(candidate, device=device, max_context=1200)
        stream.decoder = FakeDecoder()
        stream.playback_enabled = True
        original = stream.stepper.step
        marks = []

        def slow(frame):
            marks.append(stream.capture_reads)
            time.sleep(0.12)
            marks.append(stream.capture_reads)
            return original(frame)

        stream.stepper.step = slow
        stream.start()
        try:
            def feed():
                time.sleep(0.03)
                for _ in range(8):
                    device.add(np.zeros(HOP, dtype=np.float32))
                    time.sleep(0.005)

            threading.Thread(target=feed, daemon=True).start()
            self.assertTrue(stream.submit_codes(torch.zeros(8, dtype=torch.long)))
            time.sleep(0.05)
            stream.request_cancel()
            self.assertTrue(stream.wait_until_idle(2.0))
            self.assertGreaterEqual(len(marks), 2)
            self.assertGreater(marks[-1], marks[0])
            self.assertGreaterEqual(stream.stale_rejected, 1)
            self.assertEqual(stream.decoder.calls, 0)
            before = stream.capture_reads
            device.add(np.zeros(HOP, dtype=np.float32))
            time.sleep(0.08)
            self.assertGreater(stream.capture_reads, before)
            stream.stepper.step = original
            self.assertTrue(stream.submit_codes(torch.arange(8)))
            self.assertTrue(stream.wait_until_idle(2.0))
            self.assertGreaterEqual(stream.decoder.calls, 1)
            self.assertGreaterEqual(len(device.written), 1)
            self.assertGreaterEqual(device.interrupts, 1)
        finally:
            stream.stop()
        self.assertEqual(stream.workers_alive(), [])
        self.assertEqual(stream.stepper.state.cache_frames(), 0)

    def test_invalid_output_does_not_reach_playback(self):
        candidate = UntrainedCandidate()
        stream = NeuralStream(candidate, max_context=1200)
        stream.decoder = FakeDecoder()

        def bad(_frame):
            return {
                "codes": torch.tensor([1024, 0, 0, 0, 0, 0, 0, 0]),
                "seconds": 0.001,
                "deadline_miss": False,
                "natural_speech": False,
            }

        stream.stepper.step = bad
        stream.start()
        try:
            stream.submit_codes(torch.zeros(8, dtype=torch.long))
            self.assertTrue(stream.wait_until_idle(1.0))
            self.assertGreaterEqual(stream.invalid_outputs, 1)
            self.assertEqual(stream.decoder.calls, 0)
            self.assertEqual(stream.played, 0)
        finally:
            stream.stop()

    def test_pending_work_is_bounded_and_drained_on_cancel(self):
        candidate = UntrainedCandidate()
        stream = NeuralStream(candidate, max_context=1200, infer_limit=1)
        for _ in range(3):
            stream.submit_codes(torch.zeros(8, dtype=torch.long))
        self.assertEqual(stream.infer_q.depth(), 1)
        self.assertGreaterEqual(stream.infer_q.dropped, 1)
        drained = stream.request_cancel()["drained"]
        self.assertGreaterEqual(drained, 1)
        self.assertEqual(stream.infer_q.depth(), 0)
        self.assertFalse(stream.submit_codes(torch.tensor([9] * 7)))
        self.assertGreaterEqual(stream.invalid_inputs, 1)

    def test_callbacks_do_not_call_the_model(self):
        source = inspect.getsource(MacAudioDevice._on_input) + inspect.getsource(MacAudioDevice._on_output)
        self.assertNotIn("sequence_forward", source)
        self.assertNotIn("NeuralStream", source)
        self.assertNotIn("md023", source)

    def test_frozen_assets_package_and_training_gate(self):
        report = frozen_report()
        self.assertTrue(report["dialogue_d1_unchanged"])
        self.assertTrue(report["adapter_unchanged"])
        self.assertTrue(report["checkpoint_unchanged"])
        self.assertTrue(report["configuration_unchanged"])
        self.assertEqual(report["hashes"]["configuration_sha256"], EXPECTED["configuration_sha256"])
        candidate = UntrainedCandidate()
        self.assertEqual(candidate.parameters, 3_982_720)
        self.assertEqual(candidate.optimizer_steps, 0)
        packaged = package_report(candidate.model)
        self.assertEqual(packaged["total_bytes"], 109_102_409)
        self.assertLess(packaged["total_bytes"], 200_000_000)
        self.assertEqual(package_bytes(weight_bytes(candidate.model))["total_bytes"], 109_102_409)
        first = weight_fingerprint(candidate.model)
        candidate.infer(1)
        self.assertEqual(weight_fingerprint(candidate.model), first)
        gate = evaluate(ROOT)
        self.assertEqual(gate["decision"], "DENY")
        self.assertFalse(gate["training_authorized"])
        status = project_status()
        self.assertEqual(status["status"], "PROJECT_ACTIVE")
        self.assertFalse(status["training_allowed"])

    def test_page_marks_the_model_untrained(self):
        session = PrototypeSession()
        body = page(session.diagnostics())
        self.assertIn("untrained", body)
        self.assertIn("Load Candidate C", body)
        self.assertIn("Start live pipeline test", body)
        self.assertNotIn("production-ready", body.lower())
        self.assertFalse(session.diagnostics()["neural"]["loaded"])
        self.assertFalse(session.diagnostics()["neural"]["trained"])


if __name__ == "__main__":
    unittest.main()
