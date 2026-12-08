import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class ScriptTests(unittest.TestCase):
    def test_validate_and_report_scripts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wav_path = root / "sample_001.wav"
            with wave.open(str(wav_path), "wb") as handle:
                handle.setnchannels(2)
                handle.setsampwidth(2)
                handle.setframerate(24000)
                handle.writeframes(b"\x00\x00" * 48000)
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    [
                        {
                            "recording_id": "sample_001",
                            "audio_path": str(wav_path),
                            "sample_rate": 24000,
                            "language": "hinglish",
                            "speaker_a_channel": 0,
                            "speaker_b_channel": 1,
                            "transcript_a": "synthetic",
                            "transcript_b": "synthetic",
                            "overlap_segments": [{"start": 0.1, "end": 0.2}],
                            "interruption_segments": [],
                            "backchannel_segments": [],
                            "consent_status": "approved",
                            "split": "validation",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            validation = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "validate_dataset.py"), str(manifest), "--root", str(root)],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(validation.returncode, 0, validation.stdout + validation.stderr)
            self.assertTrue(json.loads(validation.stdout)["ok"])

            json_out = root / "report.json"
            markdown_out = root / "report.md"
            generated = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "generate_report.py"),
                    "--json-out",
                    str(json_out),
                    "--markdown-out",
                    str(markdown_out),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(generated.returncode, 0, generated.stdout + generated.stderr)
            report = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(report["metrics"]["hinglish_quality"]["status"], "not_measured")
            self.assertIn("200 MB", markdown_out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
