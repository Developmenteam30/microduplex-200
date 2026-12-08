import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.architecture.budget import load_budget, require_under_limit  # noqa: E402


class BudgetTests(unittest.TestCase):
    def test_design_cap_is_under_200_mb(self):
        budget = load_budget(ROOT / "configs" / "student_budget.yaml")
        require_under_limit(budget)
        self.assertEqual(budget["total_params"], 87_000_000)
        self.assertEqual(budget["total_bytes"], 107_000_000)
        self.assertLess(budget["total_bytes"], 200_000_000)
        fp16_with_reserve = budget["total_params"] * 2 + 20_000_000
        self.assertLess(fp16_with_reserve, 200_000_000)
        self.assertGreater(200_000_000 - fp16_with_reserve, 0)
        self.assertLess(200_000_000 - fp16_with_reserve, 10_000_000)


if __name__ == "__main__":
    unittest.main()
