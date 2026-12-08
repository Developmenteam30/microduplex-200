import hashlib
import inspect
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, GroupedAttention  # noqa: E402
from microduplex.live_pipeline import (  # noqa: E402
    HOP,
    DialogueRuntime,
    MacSpeechPipeline,
    PlaybackBuffer,
    load_frozen_codec,
)
from microduplex.mac_audio import MODEL_RATE, convert_to_device_rate, convert_to_model_rate  # noqa: E402

ADAPTER = ROOT / "microduplex" / "encodec_stream.py"
EXPECTED_ADAPTER = "b7854f67b009926c35aefb2199b095e1ce65f857ec545fe7e9b45c48c531e953"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Md008APipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codec = load_frozen_codec()
        cls.pipeline = MacSpeechPipeline(codec=cls.codec, dialogue=DialogueRuntime())

    def setUp(self):
        self.pipeline.reset()

    def test_architecture_parameter_count_and_local_codec_load(self):
        self.assertEqual(sum(p.numel() for p in self.pipeline.dialogue.model.parameters()), EXPECTED_PARAMETERS)
        self.assertIn("repeat_interleave", inspect.getsource(GroupedAttention.forward))
        self.assertEqual(_sha256(ADAPTER), EXPECTED_ADAPTER)
        self.assertNotIn("torch.save", inspect.getsource(sys.modules["microduplex.live_pipeline"]))
        import torch.hub

        original = torch.hub.load_state_dict_from_url

        def refuse(*_args, **_kwargs):
            raise AssertionError("codec load tried to use the network")

        torch.hub.load_state_dict_from_url = refuse
        try:
            model = load_frozen_codec()
        finally:
            torch.hub.load_state_dict_from_url = original
        self.assertEqual(int(model.sample_rate), 24_000)
        self.assertEqual(float(model.bandwidth), 6.0)

    def test_partial_tail_stays_pending_and_is_accounted(self):
        self.pipeline.process_user_audio(np.zeros(100, dtype=np.float32))
        self.assertEqual(self.pipeline.encoder.pending(), 100)
        report = self.pipeline.flush()
        self.assertEqual(report.pending_samples, 100)
        self.assertEqual(report.emitted_frames, 0)
        self.assertTrue(report.accounted)
        self.pipeline.reset()
        self.pipeline.process_user_audio(np.zeros(2240 + 100, dtype=np.float32))
        report = self.pipeline.flush()
        self.assertEqual(report.pending_samples, 100)
        self.assertEqual(self.pipeline.counters.frames, 7)
        self.assertTrue(report.accounted)
        self.assertEqual(self.pipeline.counters.input_samples, 7 * HOP + 100)

    def test_eight_codebooks_heads_and_deterministic_stack(self):
        left = DialogueRuntime()
        right = DialogueRuntime()
        user = torch.arange(8).view(1, 8)
        for _ in range(3):
            a = left.step(user)
            b = right.step(user)
            self.assertTrue(torch.equal(a.codes, b.codes))
            self.assertEqual(tuple(a.codes.shape), (1, 8))
            self.assertEqual(tuple(a.user_activity.shape), (1, 2))
            self.assertEqual(tuple(a.companion_activity.shape), (1, 2))
            self.assertEqual(tuple(a.turn_mode.shape), (1, 4))
            user = (user + 1) % 1024

    def test_duplex_controls_keep_cache_and_do_not_claim_semantics(self):
        report = self.pipeline.exercise_duplex()
        self.assertGreater(report["user_while_companion_silent_frames"], 0)
        self.assertTrue(report["companion_audio_generated"])
        self.assertTrue(report["both_code_streams_present_in_step"])
        self.assertTrue(report["frame_index_unchanged_by_interrupt"])
        self.assertEqual(report["cache_frames_before_interrupt"], report["cache_frames_after_interrupt"])
        self.assertGreater(report["recovery_frames"], 0)
        self.assertEqual(report["pending_after_partial"], 100)
        self.assertEqual(report["heads"]["codebook_steps"], 8)
        self.assertFalse(report["semantic_backchannel"])
        self.assertFalse(report["semantic_turn_taking"])
        self.assertGreater(report["interrupt_dropped_samples"], 0)

    def test_playback_queue_is_bounded(self):
        buffer = PlaybackBuffer(max_chunks=2)
        for _ in range(5):
            buffer.write(np.ones(HOP, dtype=np.float32))
        self.assertEqual(buffer.depth(), 2)
        self.assertGreater(buffer.dropped_chunks, 0)
        self.assertEqual(buffer.clear(), 2 * HOP)
        self.assertEqual(buffer.depth(), 0)

    def test_rate_conversion_keeps_the_odd_sample(self):
        audio, held = convert_to_model_rate(np.array([0, 2, 0, 2, 4], dtype=np.float32), MODEL_RATE * 2, np.zeros(0))
        self.assertTrue(np.allclose(audio, [1, 1]))
        self.assertEqual(held.tolist(), [4])
        more, held = convert_to_model_rate(np.array([6], dtype=np.float32), MODEL_RATE * 2, held)
        self.assertTrue(np.allclose(more, [5]))
        self.assertEqual(held.size, 0)
        self.assertEqual(convert_to_device_rate(np.array([1, 2], dtype=np.float32), MODEL_RATE * 2).tolist(), [1, 1, 2, 2])
        same, _held = convert_to_model_rate(np.ones(4, dtype=np.float32), MODEL_RATE, np.zeros(0))
        self.assertEqual(same.tolist(), [1, 1, 1, 1])

    def test_drop_output_discards_queued_audio_only(self):
        from microduplex.mac_audio import MacAudioDevice

        device = MacAudioDevice()
        device.write(np.ones(HOP, dtype=np.float32))
        device.write(np.ones(HOP, dtype=np.float32))
        self.assertEqual(device.drop_output(), 2 * HOP)
        self.assertEqual(device.output_depth(), 0)

    def test_sample_time_gap_counts_rewind_and_skip(self):
        from microduplex.mac_audio import MacAudioDevice

        device = MacAudioDevice()
        device._note_input_time(0, HOP)
        device._note_input_time(HOP, HOP)
        device._note_input_time(HOP * 2, HOP)
        self.assertEqual(device.duplicated_input_chunks, 0)
        self.assertEqual(device.device_input_gaps, 0)
        device._note_input_time(HOP * 2, HOP)
        self.assertEqual(device.duplicated_input_chunks, 1)
        device._note_input_time(HOP * 8, HOP)
        self.assertEqual(device.device_input_gaps, 1)

    def test_callbacks_do_not_call_the_model(self):
        from microduplex import mac_audio

        source = inspect.getsource(mac_audio.MacAudioDevice)
        self.assertNotIn("step_variant", source)
        self.assertNotIn("encode", source)
        self.assertNotIn("Dialogue", source)


if __name__ == "__main__":
    unittest.main()
