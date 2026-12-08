"""MD-021 audio session checks. No microphone is opened here."""

import queue
import unittest
from pathlib import Path

import numpy as np

from microduplex.mac_audio import MODEL_RATE, AudioHardwareError, convert_to_model_rate
from microduplex.md011_experimental import package_bytes, weight_bytes
from microduplex.md020_candidate import UntrainedCandidate
from microduplex.md021_io import HOP, IoSession, test_tone
from microduplex.project_gate import project_status
from microduplex.training_gate import evaluate

ROOT = Path(__file__).resolve().parents[2]


class FakeDevice:
    def __init__(self, fail: str | None = None, limit: int = 2):
        self.fail = fail
        self.limit = limit
        self.started = False
        self.playback_armed = False
        self.outputs: list[np.ndarray] = []
        self.inputs: queue.Queue = queue.Queue(maxsize=limit)
        self.dropped_input_chunks = 0
        self.output_underruns = 0
        self.closed = False

    def start(self) -> None:
        if self.fail:
            raise AudioHardwareError(self.fail, 1)
        self.started = True

    def close(self) -> None:
        self.started = False
        self.closed = True

    def write(self, samples: np.ndarray) -> bool:
        self.playback_armed = True
        if len(self.outputs) >= self.limit:
            self.outputs.pop(0)
        self.outputs.append(np.asarray(samples))
        return True

    def drop_output(self) -> int:
        dropped = int(sum(chunk.size for chunk in self.outputs))
        self.outputs.clear()
        self.playback_armed = False
        return dropped

    def read(self, timeout: float):
        try:
            return self.inputs.get(timeout=timeout)
        except queue.Empty:
            return None

    def input_depth(self) -> int:
        return self.inputs.qsize()

    def output_depth(self) -> int:
        return len(self.outputs)


class Md021AudioTests(unittest.TestCase):
    def test_capture_stays_off_until_started_and_permission_failure_is_an_error(self):
        idle = IoSession()
        self.assertEqual(idle.state, "not_started")
        self.assertEqual(idle.start_microphone()["state"], "error")
        denied = IoSession(FakeDevice(fail="permission denied"))
        report = denied.start_microphone()
        self.assertEqual(report["state"], "error")
        self.assertIn("permission", report["error"])
        self.assertEqual(denied.saved_paths() if hasattr(denied, "saved_paths") else denied.status()["saved_audio_files"], [])

    def test_barge_in_clears_output_and_capture_continues(self):
        device = FakeDevice()
        session = IoSession(device, threshold=0.2)
        self.assertEqual(session.start_microphone()["state"], "listening")
        session.start_playback()
        self.assertEqual(len(device.outputs), 1)
        quiet = session.observe(np.zeros(HOP, dtype=np.float32), perf=1.0)
        self.assertFalse(quiet["cancelled"])
        loud = session.observe(np.full(HOP, 0.5, dtype=np.float32), perf=1.013)
        self.assertTrue(loud["cancelled"])
        self.assertEqual(device.output_depth(), 0)
        self.assertEqual(session.state, "listening")
        self.assertTrue(device.started)
        self.assertTrue(loud["capture_continues"])
        self.assertGreater(session.status()["cancellation"]["n"], 0)
        session.mark_disconnected()
        self.assertEqual(session.state, "error")
        self.assertTrue(device.closed)
        session.stop_microphone()
        self.assertEqual(session.state, "not_started")

    def test_input_queue_stays_bounded_and_assets_stay_frozen(self):
        audio, held = convert_to_model_rate(np.ones(5, dtype=np.float32), MODEL_RATE * 2, np.zeros(0))
        self.assertEqual(audio.size, 2)
        self.assertEqual(held.size, 1)
        device = FakeDevice(limit=1)
        device.start()
        self.assertTrue(device.write(test_tone()))
        self.assertTrue(device.write(test_tone()))
        self.assertEqual(device.output_depth(), 1)
        model = UntrainedCandidate()
        self.assertFalse(model.trained)
        self.assertEqual(model.optimizer_steps, 0)
        self.assertEqual(model.parameters, 3_982_720)
        packaged = package_bytes(weight_bytes(model.model))
        self.assertLess(packaged["total_bytes"], 200_000_000)
        self.assertEqual(packaged["total_bytes"], 109_102_409)
        self.assertEqual(project_status()["status"], "PROJECT_ACTIVE")
        self.assertFalse(project_status()["training_allowed"])
        gate = evaluate(ROOT)
        self.assertEqual(gate["decision"], "DENY")
        self.assertFalse(gate["training_authorized"])
        self.assertEqual(session_files(), [])


def session_files() -> list[Path]:
    folder = ROOT / "datasets" / "collection"
    return [path for path in folder.glob("*.wav")]


if __name__ == "__main__":
    unittest.main()
