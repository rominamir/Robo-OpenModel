from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import suite_assets as assets


class SuiteEvidence(unittest.TestCase):
    def test_missing_files_are_blockers(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = assets.inspect(root, root/"missing")
            self.assertFalse(result["execution_ready"])
            self.assertFalse(result["evidence_staged"])
            self.assertEqual(set(result["unverified_paper_dependencies"]), {"patch", "wisp", "targeted"})

    def test_corrupt_cache_is_preserved(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / next(iter(assets.FILES))
            path.write_bytes(b"wrong revision")
            with self.assertRaises(ValueError):
                assets.stage(root, root/"repo")
            self.assertEqual(path.read_bytes(), b"wrong revision")
            self.assertFalse((root/"repo").exists())

    def test_dirty_checkout_cannot_supply_task_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/".git").mkdir()
            from unittest.mock import patch
            with patch.object(assets, "git", side_effect=[assets.PIN, "?? injected"]):
                result = assets.inspect(root, root)
            self.assertFalse(result["robotwin"]["clean_pinned_checkout"])
            self.assertFalse(any(result["robotwin"]["file_hashes"].values()))
