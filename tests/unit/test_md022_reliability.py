"""MD-022 playback queue checks. These tests do not open the microphone."""

import inspect
import threading
import unittest

import numpy as np

from microduplex.mac_audio import HOP, MacAudioDevice
from microduplex.md011_experimental import package_bytes, weight_bytes
from microduplex.md020_candidate import UntrainedCandidate
from microduplex.md022_ring import SampleRing
from microduplex.project_gate import project_status
from microduplex.training_gate import evaluate

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


class Md022ReliabilityTests(unittest.TestCase):
    def test_ring_wraps_and_drops_oldest_when_full(self):
        ring = SampleRing(4)
        accepted, discarded = ring.push_drop_oldest(np.array([1, 2, 3], dtype=np.float32))
        self.assertEqual((accepted, discarded), (3, 0))
        dest = np.zeros(2, dtype=np.float32)
        self.assertEqual(ring.pull(dest), 2)
        self.assertEqual(dest.tolist(), [1, 2])
        accepted, discarded = ring.push_drop_oldest(np.array([4, 5, 6, 7], dtype=np.float32))
        self.assertEqual(discarded, 1)
        self.assertEqual(ring.size(), 4)
        out = np.ones(4, dtype=np.float32)
        self.assertEqual(ring.pull(out), 4)
        self.assertEqual(out.tolist(), [4, 5, 6, 7])
        self.assertEqual(ring.clear(), 0)

    def test_ring_pull_is_safe_from_a_second_thread(self):
        ring = SampleRing(128)
        ring.push_drop_oldest(np.arange(64, dtype=np.float32))
        errors = []

        def pull() -> None:
            try:
                dest = np.zeros(8, dtype=np.float32)
                for _ in range(20):
                    ring.pull(dest)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=pull) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertLessEqual(ring.size(), 128)

    def test_output_callback_does_not_block_or_call_the_model(self):
        source = inspect.getsource(MacAudioDevice._on_output)
        self.assertNotIn("sleep", source)
        self.assertNotIn("step_variant", source)
        self.assertNotIn("Dialogue", source)
        device = MacAudioDevice()
        device.write(np.ones(HOP, dtype=np.float32))
        device.write(np.ones(HOP, dtype=np.float32))
        self.assertEqual(device.drop_output(), 2 * HOP)
        self.assertEqual(device.output_depth(), 0)
        self.assertFalse(device.playback_armed)
        with self.assertRaises(Exception):
            device.set_output_buffer_ms(7)
        device.set_output_buffer_ms(20)
        self.assertEqual(device.output_buffer_ms, 20)
        info = device.interrupt_output()
        self.assertIsNone(info["acoustic_ms"])
        self.assertIn("application_ms", info)
        self.assertIn("hardware_ms", info)

    def test_export_has_no_samples_and_training_stays_closed(self):
        device = MacAudioDevice()
        device.reset_counters()
        self.assertEqual(device.output_underruns, 0)
        model = UntrainedCandidate()
        self.assertEqual(model.parameters, 3_982_720)
        self.assertEqual(model.optimizer_steps, 0)
        self.assertEqual(package_bytes(weight_bytes(model.model))["total_bytes"], 109_102_409)
        self.assertFalse(project_status()["training_allowed"])
        gate = evaluate(ROOT)
        self.assertEqual(gate["decision"], "DENY")
        self.assertFalse(gate["training_authorized"])


if __name__ == "__main__":
    unittest.main()
