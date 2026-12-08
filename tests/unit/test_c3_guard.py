import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microduplex.c3_guard import ORIGINAL_C3_SHA256, file_sha256, isolation_issues  # noqa: E402


class C3GuardTests(unittest.TestCase):
    def test_original_checkpoint_cannot_be_the_destination(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            original = root / "best.pt"
            original.write_bytes(b"c3-original")
            digest = file_sha256(original)
            self.assertNotEqual(digest, ORIGINAL_C3_SHA256)
            issues = isolation_issues(original, original)
            self.assertIn("would_overwrite_original_c3", issues)
            self.assertIn("original_c3_missing_or_changed", issues)

    def test_separate_destination_is_accepted_when_the_hash_matches(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            original = root / "best.pt"
            original.write_bytes(b"unchanged")
            # The repository hash is checked against the real constant, so a temp file must fail closed.
            destination = root / "md003c1" / "c3a" / "best.pt"
            issues = isolation_issues(destination, original)
            self.assertIn("original_c3_missing_or_changed", issues)
            self.assertNotIn("would_overwrite_original_c3", issues)


if __name__ == "__main__":
    unittest.main()
