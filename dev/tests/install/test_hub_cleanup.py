import tempfile
import unittest
from pathlib import Path

from install import hub


class HubCleanupSafetyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache = Path(temporary.name)
        self.repo = self.cache / hub.folder_name("owner/model")
        self.commit = "a" * 40
        self.other = "b" * 40
        self.snapshot = self.repo / "snapshots" / self.commit
        self.snapshot.mkdir(parents=True)
        self.blob = self.repo / "blobs" / ("c" * 64)
        self.blob.parent.mkdir(parents=True, exist_ok=True)
        self.blob.write_bytes(b"weight")
        self.entry = self.snapshot / "weight"
        self.entry.symlink_to(self.blob)

    def test_release_preserves_unrelated_cache_directories(self):
        refs = self.repo / "refs"
        refs.mkdir()
        (refs / "main").write_text(self.other)
        trees = self.repo / "trees" / "other"
        trees.mkdir(parents=True)
        (trees / "keep").write_text("other tool")
        noexist = self.repo / ".no_exist" / "user"
        noexist.mkdir(parents=True)
        (noexist / "keep").write_text("user file")

        hub.release([self.entry], [], [])

        self.assertEqual((refs / "main").read_text(), self.other)
        self.assertEqual((trees / "keep").read_text(), "other tool")
        self.assertEqual((noexist / "keep").read_text(), "user file")

    def test_release_removes_a_fully_empty_repository(self):
        hub.release([self.entry], [], [])
        self.assertFalse(self.repo.exists())


if __name__ == "__main__":
    unittest.main()
