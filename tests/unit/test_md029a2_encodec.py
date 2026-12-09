"""CPU EnCodec preflight. Loads the local frozen checkpoint. Does not train."""

import sys
import time
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.live_pipeline import (  # noqa: E402
    FROZEN_ENCODEC_BYTES,
    FROZEN_ENCODEC_SHA256,
    load_frozen_codec,
    require_frozen_encodec_checkpoint,
)
from microduplex.md023_pipeline import current_rss_bytes  # noqa: E402


class FrozenEnCodecPreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = require_frozen_encodec_checkpoint()
        cls.rss_before = current_rss_bytes()
        started = time.perf_counter()
        cls.model = load_frozen_codec()
        cls.load_seconds = time.perf_counter() - started
        cls.rss_after_load = current_rss_bytes()

    def test_checkpoint_path_size_and_hash_contract(self):
        self.assertEqual(self.path.name, "encodec_24khz-d7cc33bc.th")
        self.assertTrue(self.path.is_file())
        self.assertEqual(self.path.stat().st_size, FROZEN_ENCODEC_BYTES)
        again = require_frozen_encodec_checkpoint()
        self.assertEqual(again, self.path)
        self.assertEqual(FROZEN_ENCODEC_SHA256, "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf")

    def test_model_is_cpu_eval_24khz_6kbps_with_eight_codebooks(self):
        model = self.model
        devices = {parameter.device.type for parameter in model.parameters()}
        self.assertEqual(devices, {"cpu"})
        device = next(model.parameters()).device
        self.assertFalse(model.training)
        self.assertEqual(int(model.sample_rate), 24000)
        self.assertEqual(float(model.bandwidth), 6.0)
        active = model.quantizer.get_num_quantizers_for_bandwidth(model.frame_rate, model.bandwidth)
        self.assertEqual(active, 8)
        print(
            "PREFLIGHT"
            f" path={self.path}"
            f" bytes={self.path.stat().st_size}"
            f" sha256={FROZEN_ENCODEC_SHA256}"
            f" device={device.type}"
            f" segment={model.segment}"
            f" channels={int(model.channels)}"
            f" training={model.training}"
            f" sample_rate={int(model.sample_rate)}"
            f" bandwidth={float(model.bandwidth)}"
            f" frame_rate={float(model.frame_rate)}"
            f" active_codebooks={active}"
            f" quantizer_n_q={int(model.quantizer.n_q)}"
            f" bins={int(model.quantizer.bins)}"
            f" load_seconds={self.load_seconds:.4f}"
            f" rss_before={self.rss_before}"
            f" rss_after_load={self.rss_after_load}"
        )

    def test_synthetic_one_second_encode_decode_is_finite(self):
        model = self.model
        generator = torch.Generator(device="cpu")
        generator.manual_seed(20261209)
        samples = int(model.sample_rate)
        waveform = torch.randn(1, 1, samples, generator=generator, dtype=torch.float32) * 0.05
        self.assertTrue(torch.isfinite(waveform).all())
        encode_started = time.perf_counter()
        with torch.inference_mode():
            encoded = model.encode(waveform)
        encode_seconds = time.perf_counter() - encode_started
        rss_after_encode = current_rss_bytes()
        self.assertEqual(len(encoded), 1)
        codes, scale = encoded[0]
        self.assertEqual(codes.shape[0], 1)
        self.assertEqual(codes.shape[1], 8)
        self.assertGreater(codes.shape[2], 0)
        self.assertTrue(torch.isfinite(codes.float()).all())
        self.assertGreaterEqual(int(codes.min()), 0)
        self.assertLess(int(codes.max()), int(model.quantizer.bins))
        decode_started = time.perf_counter()
        with torch.inference_mode():
            decoded = model.decode(encoded)
        decode_seconds = time.perf_counter() - decode_started
        rss_after_decode = current_rss_bytes()
        self.assertEqual(decoded.shape[0], 1)
        self.assertEqual(decoded.shape[1], 1)
        self.assertTrue(torch.isfinite(decoded).all())
        self.assertEqual(int(model.sample_rate), 24000)
        readings = [value for value in (self.rss_before, self.rss_after_load, rss_after_encode, rss_after_decode) if value is not None]
        peak = max(readings) if readings else None
        print(
            "PREFLIGHT_AUDIO"
            f" input_shape={tuple(waveform.shape)}"
            f" input_samples={samples}"
            f" codes_shape={tuple(codes.shape)}"
            f" scale={None if scale is None else tuple(scale.shape)}"
            f" decoded_shape={tuple(decoded.shape)}"
            f" decoded_samples={int(decoded.shape[-1])}"
            f" sample_rate={int(model.sample_rate)}"
            f" encode_seconds={encode_seconds:.4f}"
            f" decode_seconds={decode_seconds:.4f}"
            f" rss_after_encode={rss_after_encode}"
            f" rss_after_decode={rss_after_decode}"
            f" rss_peak={peak}"
        )
        again = require_frozen_encodec_checkpoint()
        self.assertEqual(again.stat().st_size, FROZEN_ENCODEC_BYTES)


if __name__ == "__main__":
    unittest.main()
