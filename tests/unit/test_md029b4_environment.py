"""MD-029B.4 stops without a Windows CPython 3.12.13. Does not train."""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXISTING_PYTHON = Path(r"C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe")
ISOLATED_ENV = ROOT / ".venv-md029b4-py31213-torch222"


class IsolatedEnvironmentGateTests(unittest.TestCase):
    def test_existing_python_31210_is_unchanged(self):
        self.assertTrue(EXISTING_PYTHON.is_file())
        completed = subprocess.run(
            [str(EXISTING_PYTHON), "-c", "import sys; print(sys.version.split()[0])"],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.stdout.strip(), "3.12.10")

    def test_isolated_31213_environment_was_not_created(self):
        self.assertFalse((ISOLATED_ENV / "Scripts" / "python.exe").exists())
        self.assertNotEqual(sys.version.split()[0], "3.12.13")


if __name__ == "__main__":
    unittest.main()
