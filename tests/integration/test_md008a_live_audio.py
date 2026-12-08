"""Live microphone and speaker check. A closed or silent device fails this test."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.live_pipeline import DialogueRuntime, MacSpeechPipeline, load_frozen_codec  # noqa: E402
from microduplex.mac_audio import probe_devices  # noqa: E402


class Md008ALiveAudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec = load_frozen_codec()
        cls.pipeline = MacSpeechPipeline(codec=cls.codec, dialogue=DialogueRuntime())

    def test_devices_capture_and_the_pipeline_plays(self):
        probe = probe_devices(1.0)
        self.assertTrue(probe.get("opened"), probe)
        self.assertTrue(probe.get("non_silent_input"), probe)
        self.assertTrue(probe.get("output_callbacks_ran"), probe)
        self.assertEqual(probe.get("duplicated_input_chunks"), 0)
        self.pipeline.reset()
        live = self.pipeline.run_live(1.5)
        self.assertGreater(live["input_callbacks"], 0)
        self.assertGreater(live["output_callbacks"], 0)
        self.assertGreater(live["frames"], 0)
        self.assertTrue(live["pending_accounted"])
        self.assertEqual(live["duplicated_input_chunks"], 0)
        self.assertGreater(self.pipeline.counters.companion_samples, 0)
        self.assertTrue(np.isfinite(self.pipeline.counters.records[-1].complete_ms))


if __name__ == "__main__":
    unittest.main()
