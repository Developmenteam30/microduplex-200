import unittest

try:
    import torch
    from encodec.model import EncodecModel
    from microduplex.encodec_stream import EncodecStreamSession, priming_samples
except Exception:
    torch = None


@unittest.skipUnless(torch is not None, "torch or encodec is not installed in this interpreter")
class EncodecStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = EncodecModel.encodec_model_24khz()
        cls.model.set_target_bandwidth(6.0)
        cls.model.eval()

    def test_sessions_are_isolated_and_match_offline_after_reset(self):
        torch.manual_seed(4)
        audio = torch.randn(1, 1, 4800)
        other = torch.randn(1, 1, 4800)
        with torch.no_grad():
            offline = self.model(audio)[0, 0].numpy()
        samples = audio[0, 0].numpy()
        first = EncodecStreamSession(self.model)
        second = EncodecStreamSession(self.model)
        head = first.push(samples[:2240])
        second.push(other[0, 0, :2240].numpy())
        streamed = _join(head, _all(first, samples[2240:], 480))
        self.assertEqual(streamed.shape[0], samples.shape[0])
        self.assertLess(float(abs(streamed - offline).max()), 1e-4)
        first.reset()
        again = _all(first, samples, 480)
        self.assertLess(float(abs(again - offline).max()), 1e-4)
        self.assertEqual(priming_samples(self.model), 2240)
        self.assertEqual(first.pending.size, 0)


def _all(session, samples, chunk):
    import numpy as np

    pieces = [session.push(samples[start : start + chunk]) for start in range(0, samples.shape[0], chunk)]
    tail = session.flush()
    if tail.size:
        pieces.append(tail)
    return np.concatenate([piece for piece in pieces if piece.size])


def _join(head, tail):
    import numpy as np

    return np.concatenate([head, tail])


if __name__ == "__main__":
    unittest.main()
