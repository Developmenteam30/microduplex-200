import unittest

try:
    import torch
except Exception:
    torch = None


class FSQGuardTests(unittest.TestCase):
    def test_previous_experiment_directories_are_refused(self):
        from pathlib import Path

        from microduplex.fsq_guard import destination_issues

        self.assertIn("destination_overwrites_previous_experiment", destination_issues(Path("checkpoints/md003b3/c3/best.pt")))
        self.assertIn("destination_overwrites_previous_experiment", destination_issues(Path("checkpoints/md003c2/c3d/best.pt")))
        self.assertEqual(destination_issues(Path("checkpoints/md003d1/fsq/best.pt")), [])

    def test_d3_cannot_write_the_step_300_checkpoint(self):
        from pathlib import Path

        from microduplex.fsq_guard import d3_destination_issues

        self.assertEqual(d3_destination_issues(Path("checkpoints/md003d3/fsq/best.pt")), [])
        self.assertIn("destination_overwrites_previous_experiment", d3_destination_issues(Path("checkpoints/md003d1/fsq/best.pt")))
        self.assertIn("destination_overwrites_previous_experiment", d3_destination_issues(Path("checkpoints/md003c2/c3d/best.pt")))


@unittest.skipUnless(torch is not None, "torch is not installed in this interpreter")
class FSQTests(unittest.TestCase):
    def test_quantizer_has_no_table_and_round_trips_its_codes(self):
        from microduplex.codec.fsq import FSQCodec, FiniteScalarQuantizer

        quantizer = FiniteScalarQuantizer()
        self.assertEqual(sum(parameter.numel() for parameter in quantizer.parameters()), 0)
        latent = torch.randn(1, 16, 4, requires_grad=True)
        values, codes = quantizer(latent)
        restored = quantizer.dequantize(codes)
        self.assertTrue(torch.equal(values, restored))
        self.assertGreaterEqual(int(codes.min()), 0)
        self.assertLess(int(codes.max()), max(quantizer.levels))
        values.sum().backward()
        self.assertTrue(torch.isfinite(latent.grad).all())
        self.assertGreater(float(latent.grad.abs().sum()), 0)

    def test_forward_and_stream_stay_finite(self):
        from microduplex.codec.fsq import HOP, FSQCodec, stream_roundtrip

        model = FSQCodec()
        waveform = torch.randn(1, 1, HOP * 4)
        prediction, codes = model(waveform)
        loss = prediction.square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(prediction).all())
        self.assertEqual(tuple(codes.shape), (1, 16, 4))
        for parameter in model.parameters():
            if parameter.grad is not None:
                self.assertTrue(torch.isfinite(parameter.grad).all())
        model.zero_grad(set_to_none=True)
        with torch.inference_mode():
            offline, _codes = model(waveform)
            streamed = stream_roundtrip(model, waveform)
        self.assertLess(float((offline - streamed).abs().max()), 1e-4)

    def test_balance_weights_follow_gradient_norms(self):
        from microduplex.codec.objectives import reconstruction_balance_weights

        norms = {"waveform_l1": 0.038, "log_magnitude": 3.39, "spectral_convergence": 122.3}
        chosen = reconstruction_balance_weights(norms)
        weights = chosen["weights"]
        effective = [weights[name] * norms[name] for name in norms]
        self.assertAlmostEqual(max(effective), min(effective), places=6)
        self.assertLess(weights["waveform_l1"], 500)
        self.assertFalse(chosen["loss_values_used"])


if __name__ == "__main__":
    unittest.main()
