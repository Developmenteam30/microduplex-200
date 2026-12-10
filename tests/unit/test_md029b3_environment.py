"""MD-029B.3 environment gate. Does not train or export a dataset."""

import platform
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

HISTORICAL_SYSTEM = "Darwin"
HISTORICAL_PYTHON = "3.12.13"
HISTORICAL_TORCH = "2.2.2"
CANONICAL_DIR = ROOT / "artifacts" / "md029b3"


def historical_environment_present() -> bool:
    return (
        platform.system() == HISTORICAL_SYSTEM
        and platform.python_version() == HISTORICAL_PYTHON
        and torch.__version__ == HISTORICAL_TORCH
    )


class HistoricalEnvironmentGateTests(unittest.TestCase):
    def test_this_process_is_not_the_recorded_mac_environment(self):
        self.assertFalse(historical_environment_present())
        self.assertEqual(platform.system(), "Windows")
        self.assertEqual(platform.python_version(), "3.12.10")
        self.assertEqual(torch.__version__, "2.11.0+cpu")

    def test_no_canonical_historical_artifact_is_declared(self):
        self.assertFalse(CANONICAL_DIR.exists())
        self.assertFalse(list(ROOT.glob("md028_canonical*")))


if __name__ == "__main__":
    unittest.main()
