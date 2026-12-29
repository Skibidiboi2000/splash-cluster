import hashlib
import tempfile
import unittest
from pathlib import Path

from install import assembly, models


class HeldAssemblyTests(unittest.TestCase):
    def test_rebuild_refuses_a_held_damaged_assembly(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "models"
            source = Path(temporary) / "weight.bin"
            source.write_bytes(b"original")
            stat = source.stat()
            record = {
                "version": 1,
                "model": "owner/model",
                "family": "Flint",
                "target_format": "mlx-affine",
                "vision_format": "none",
                "sources": {
                    "target": {"repo": "owner/model", "revision": "a" * 40},
                    "draft": {"repo": "owner/draft", "revision": "b" * 40},
                },
                "files": {
                    "weight": {
                        "path": str(source),
                        "bytes": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns,
                        "digest": hashlib.sha256(source.read_bytes()).hexdigest(),
                    }
                },
            }
            files = {"weight": source}
            destination = assembly.build(root, record, files)
            link = root / ".selections" / "model"
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(destination)
            _, held_record = assembly.hold(link)
            try:
                old_inode = destination.stat().st_ino
                (destination / "model.json").write_text("{broken")
                self.assertTrue(assembly.is_held(destination))

                with self.assertRaises(models.ModelError):
                    assembly.build(root, record, files, current=link)

                self.assertEqual(destination.stat().st_ino, old_inode)
                self.assertEqual(
                    (destination / "model.json").read_text(), "{broken"
                )
            finally:
                held_record.close()


if __name__ == "__main__":
    unittest.main()
