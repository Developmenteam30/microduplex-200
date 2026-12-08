import math
import unittest

try:
    import torch
except Exception:  # pragma: no cover - system CPython has no torch
    torch = None


@unittest.skipUnless(torch is not None, "torch is not installed in this interpreter")
class SpectralStabilityTests(unittest.TestCase):
    def test_silent_near_silent_speech_and_mixed_batches_stay_finite(self):
        from microduplex.codec.objectives import stable_spectral_objective

        length = 7680
        silent = torch.zeros(1, 1, length)
        near = torch.full((1, 1, length), 1e-8)
        time = torch.arange(length, dtype=torch.float32)
        speech = (0.1 * torch.sin(2 * math.pi * 220 * time / 24000)).view(1, 1, -1)
        quiet_speech = speech * 1e-4
        cases = {
            "silent": silent,
            "near_silent": near,
            "speech": speech,
            "low_amplitude": quiet_speech,
            "mixed": torch.cat([silent, speech], dim=0),
        }
        for name, target in cases.items():
            prediction = (target * 0.5).detach().requires_grad_(True)
            if name == "silent":
                prediction = (0.2 * torch.sin(2 * math.pi * 220 * time / 24000)).view(1, 1, -1).detach().requires_grad_(True)
            penalty = torch.zeros((), requires_grad=True)
            loss, stats = stable_spectral_objective(prediction, target, penalty)
            loss.backward()
            self.assertTrue(math.isfinite(float(loss)), name)
            self.assertTrue(math.isfinite(float(stats["spectral_convergence"])), name)
            self.assertTrue(torch.isfinite(prediction.grad).all(), name)
            self.assertLess(float(stats["spectral_convergence"]), 100.0, name)
        silent_prediction = (0.2 * torch.sin(2 * math.pi * 220 * time / 24000)).view(1, 1, -1)
        _loss, silent_stats = stable_spectral_objective(silent_prediction, silent, torch.zeros(()))
        self.assertEqual(silent_stats["active_frames"], 0)
        self.assertEqual(silent_stats["spectral_convergence"], 0.0)
        _loss, speech_stats = stable_spectral_objective(speech * 0.5, speech, torch.zeros(()))
        self.assertGreater(speech_stats["active_frames"], 0)
        self.assertGreater(speech_stats["spectral_convergence"], 0.0)


@unittest.skipUnless(torch is not None, "torch is not installed in this interpreter")
class DeadCodeRecoveryTests(unittest.TestCase):
    def test_dead_entries_take_stage_residuals_and_healthy_entries_stay(self):
        from microduplex.codec.codebook_recovery import DeadCodeRecovery
        from microduplex.codec.model import ResidualVectorQuantizer
        from microduplex.codec.size import CODEBOOK_SIZE, CODEBOOKS, LATENT

        quantizer = ResidualVectorQuantizer()
        with torch.no_grad():
            for book in quantizer.codebooks:
                book.weight.zero_()
                book.weight[0].fill_(1e-4)
        latent = torch.randn(1, LATENT, 4)
        optimizer = torch.optim.Adam(quantizer.parameters(), lr=1e-4)
        loss = quantizer(latent)[2]
        loss.backward()
        optimizer.step()
        healthy = [book.weight[0].detach().clone() for book in quantizer.codebooks]
        for parameter in quantizer.parameters():
            state = optimizer.state[parameter]
            state["exp_avg"].fill_(1)
            state["exp_avg_sq"].fill_(1)
        recovery = DeadCodeRecovery(CODEBOOKS, CODEBOOK_SIZE, LATENT, window=1)
        recovery.observe(quantizer)
        record = recovery.revive(quantizer, optimizer)
        for book, embedding in enumerate(quantizer.codebooks):
            self.assertTrue(torch.equal(embedding.weight[0], healthy[book]))
            self.assertEqual(record["codebooks"][book]["healthy_entries_replaced"], 0)
            self.assertGreater(record["codebooks"][book]["replaced_entries"], 0)
            self.assertEqual(float(optimizer.state[embedding.weight]["exp_avg"][3].abs().sum()), 0.0)
            self.assertEqual(float(optimizer.state[embedding.weight]["exp_avg"][0].abs().sum()), LATENT)
        quantizer.zero_grad(set_to_none=True)
        again = quantizer(latent)[2]
        again.backward()
        self.assertTrue(torch.isfinite(quantizer.codebooks[0].weight.grad).all())
        used = set(int(value) for value in quantizer.last_indices[0, 0].tolist())
        self.assertGreater(len(used), 1)
        self.assertIsNone(record["ema"])


if __name__ == "__main__":
    unittest.main()
