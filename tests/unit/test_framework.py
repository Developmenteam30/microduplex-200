import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation.audio.inspect import inspect_wav  # noqa: E402
from evaluation.duplex.scenarios import SCENARIOS, assess_full_duplex  # noqa: E402
from evaluation.languages.codes import LANGUAGE_CONDITIONS  # noqa: E402
from evaluation.overlap.metrics import interval_duration  # noqa: E402
from microduplex.package_size import PACKAGE_LIMIT_BYTES, measure_tree  # noqa: E402
from microduplex.reports import build_report, render_markdown  # noqa: E402
from microduplex.yaml_lite import parse_yaml  # noqa: E402
from research.architecture.compatibility import distillation_compatibility  # noqa: E402
from research.model_inspection.catalog import inspect_catalog  # noqa: E402


class FrameworkTests(unittest.TestCase):
    def test_wav_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tone.wav"
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(2)
                handle.setsampwidth(2)
                handle.setframerate(24000)
                handle.writeframes(b"\x00\x00" * 24000)
            info = inspect_wav(path)
            self.assertEqual(info.sample_rate, 24000)
            self.assertEqual(info.channels, 2)
            self.assertAlmostEqual(info.duration_seconds, 0.5)

    def test_full_duplex_gate_rejects_sequential_pipeline(self):
        decision = assess_full_duplex({"pipeline": "sequential_asr_tts", "concurrent_input_stream": True, "concurrent_output_stream": True})
        self.assertFalse(decision["full_duplex"])
        missing = assess_full_duplex({})
        self.assertFalse(missing["full_duplex"])
        accepted = assess_full_duplex({"concurrent_input_stream": True, "concurrent_output_stream": True})
        self.assertTrue(accepted["full_duplex"])

    def test_scenarios_cover_requested_cases(self):
        self.assertEqual([item["id"] for item in SCENARIOS], ["A", "B", "C", "D", "E", "F"])
        self.assertIn("mid_sentence_code_switch", LANGUAGE_CONDITIONS)
        self.assertEqual(interval_duration([{"start": 0.0, "end": 0.25}, {"start": 1.0, "end": 1.5}]), 0.75)

    def test_report_does_not_invent_metrics(self):
        report = build_report(experiment_id="MD-001", system={"cpu": "test"})
        self.assertIsNone(report["metrics"]["first_audio_latency_seconds"]["value"])
        self.assertFalse(report["full_duplex_claim"])
        self.assertIn("not_measured", render_markdown(report))
        with self.assertRaises(ValueError):
            build_report(
                experiment_id="MD-001",
                system={},
                metrics={"peak_ram_bytes": {"status": "not_measured", "value": 1}},
            )

    def test_package_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "student.safetensors").write_bytes(b"x" * 1000)
            (root / "notes.txt").write_text("notes", encoding="utf-8")
            measured = measure_tree(root)
            self.assertEqual(measured["neural_bytes"], 1000)
            self.assertTrue(measured["neural_package_under_limit"])
            self.assertEqual(PACKAGE_LIMIT_BYTES, 200_000_000)
            (root / "too_big.onnx").write_bytes(b"y" * (PACKAGE_LIMIT_BYTES))
            too_big = measure_tree(root)
            self.assertFalse(too_big["neural_package_under_limit"])

    def test_catalog_blocks_downloads(self):
        report = inspect_catalog(ROOT / "configs" / "models.yaml", ROOT)
        self.assertFalse(report["downloads_performed"])
        self.assertTrue(all(row["download_approved"] is False for row in report["teachers"]))
        self.assertTrue(all(row["local_present"] is False for row in report["teachers"]))

    def test_configs_parse(self):
        for name in ("models.yaml", "environment.yaml", "evaluation.yaml"):
            parsed = parse_yaml((ROOT / "configs" / name).read_text(encoding="utf-8"))
            self.assertIsInstance(parsed, dict)
        evaluation = parse_yaml((ROOT / "configs" / "evaluation.yaml").read_text(encoding="utf-8"))
        self.assertEqual([item["id"] for item in evaluation["scenarios"]], ["A", "B", "C", "D", "E", "F"])

    def test_teacher_targets_are_not_assumed_interchangeable(self):
        report = distillation_compatibility()
        self.assertTrue(report["audio_codec_files_identical"])
        self.assertFalse(report["text_tokenizers_interchangeable"])
        self.assertFalse(report["channel_convention_aligned"])

    def test_environment_script_shape(self):
        from microduplex.environment import inspect_environment

        report = inspect_environment()
        for key in ("operating_system", "cpu_architecture", "memory", "disk", "python", "pytorch", "mlx", "cuda", "mps", "llama_cpp"):
            self.assertIn(key, report)


if __name__ == "__main__":
    unittest.main()
