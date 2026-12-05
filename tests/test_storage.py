import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.fetch_macos_dependencies import unpack_wheel
from storage import prepare_storage, configure_caches


class StorageTests(unittest.TestCase):
    def test_missing_external_volume_fails_before_creating_paths(self):
        with patch("storage.os.path.ismount", return_value=False), patch("storage.Path.mkdir") as mkdir:
            with self.assertRaisesRegex(RuntimeError, "not mounted"):
                prepare_storage("/Volumes/NotMounted/repaint123")
            mkdir.assert_not_called()

    def test_project_caches_do_not_relocate_credentials(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"HF_HOME": "/internal/hf", "HF_TOKEN_PATH": "/internal/token"}):
            root = prepare_storage(temp)
            configure_caches(root)
            self.assertEqual(os.environ["HF_HOME"], "/internal/hf")
            self.assertEqual(os.environ["HF_TOKEN_PATH"], "/internal/token")
            self.assertEqual(Path(os.environ["HF_HUB_CACHE"]), root/"cache/huggingface")
            self.assertTrue(Path(os.environ["TORCH_HOME"]).is_dir())

    def test_wheel_purelib_mapping_without_hardlinks_or_chmod(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            wheel = root/"package.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("package.data/purelib/package/__init__.py", "value = 7\n")
                archive.writestr("package.dist-info/METADATA", "Name: package\n")
            target = root/"vendor"
            unpack_wheel(wheel, target)
            self.assertTrue((target/"package/__init__.py").is_file())
            self.assertTrue((target/"package.dist-info/METADATA").is_file())

    def test_wheel_paths_and_install_scripts_are_rejected(self):
        for name in ["../escape.py", "/absolute.py", "package.data/scripts/run"]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                wheel = root/"package.whl"
                with zipfile.ZipFile(wheel, "w") as archive:
                    archive.writestr(name, "unsafe")
                with self.assertRaises(ValueError):
                    unpack_wheel(wheel, root/"vendor")


if __name__ == "__main__":
    unittest.main()
