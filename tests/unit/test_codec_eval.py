import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.codec_eval import scale_audit, snr_db, stoi_pair, write_listening_package  # noqa: E402
from microduplex.external_audio import write_pcm16_wav  # noqa: E402
from microduplex.project_gate import operation_allowed, project_status  # noqa: E402


class CodecEvalTests(unittest.TestCase):
    def test_reported_snr_is_not_replaced_by_a_better_scale(self):
        reference = [0.1, -0.1] * 200
        reconstruction = [value * 10 + 0.01 for value in reference]
        raw = snr_db(reference, reconstruction)
        audit = scale_audit(reference, reconstruction)
        self.assertAlmostEqual(audit["reported_snr_db"], raw)
        self.assertFalse(audit["scale_applied_to_reported_snr"])
        self.assertLess(audit["reported_snr_db"], 0)
        self.assertGreater(audit["diagnostic_scaled_snr_db"], audit["reported_snr_db"])

    def test_short_clip_stoi_is_not_reported_as_a_score(self):
        reference = [0.1] * 7680
        result = stoi_pair(reference, [value * 0.5 for value in reference], 24000)
        self.assertEqual(result["status"], "not_valid")
        self.assertIsNone(result["stoi"])
        self.assertIsNone(result["estoi"])

    def test_listening_score_sheet_does_not_name_candidates(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            reference = root / "reference.wav"
            reconstructions = {}
            write_pcm16_wav(reference, [0.1, -0.1] * 20, 24000)
            for name in ("c1", "c2", "c3"):
                path = root / f"{name}.wav"
                write_pcm16_wav(path, [0.2, -0.2] * 20, 24000)
                reconstructions[name] = path
            result = write_listening_package([{
                "sample_id": "hindi-00",
                "language": "hindi",
                "reference": reference,
                "reconstructions": reconstructions,
            }], root / "package", seed=1)
            score_text = (root / "package" / "scores.csv").read_text(encoding="utf-8")
            self.assertEqual(result["score_header"][0], "sample_id")
            self.assertNotIn("c1", score_text)
            self.assertNotIn("c2", score_text)
            self.assertNotIn("c3", score_text)
            with (root / "package" / "scores.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)
            self.assertEqual({row["presentation_label"] for row in rows}, {"A", "B", "C"})

    def test_participant_hold_stays_closed(self):
        self.assertEqual(project_status()["status"], "PROJECT_ACTIVE")
        self.assertFalse(operation_allowed("md003b_training"))


if __name__ == "__main__":
    unittest.main()
