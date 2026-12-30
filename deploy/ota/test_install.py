import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch, call

import install


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.app = Path(tmp.name)
        self.stage = self.app / "staged"
        self.stage.mkdir()
        self.backup = self.app / "backup"
        (self.app / "webapp.py").write_text("old")
        (self.app / ".env").write_text("private")
        (self.stage / "webapp.py").write_text("new")
        (self.stage / "OTA_VERSION").write_text("version")

    def run_install(self):
        install.activate(self.app, self.stage, self.backup)

    @patch("install.wait_ready")
    @patch("install.health", return_value=[])
    @patch("install.service")
    def test_install(self, service, health, ready):
        self.run_install()
        self.assertEqual((self.app / "webapp.py").read_text(), "new")
        self.assertEqual((self.app / ".env").read_text(), "private")
        self.assertEqual(service.call_args_list, [call("is-active"), call("stop"), call("start")])

    @patch("install.wait_ready", side_effect=[RuntimeError("unhealthy"), None])
    @patch("install.health", return_value=[])
    @patch("install.service")
    def test_rollback(self, service, health, ready):
        with self.assertRaisesRegex(RuntimeError, "unhealthy"):
            self.run_install()
        self.assertEqual((self.app / "webapp.py").read_text(), "old")
        self.assertFalse((self.app / "OTA_VERSION").exists())
        self.assertEqual(ready.call_count, 2)

    @patch("install.health", return_value=[{"recording": True}])
    @patch("install.service")
    def test_busy(self, service, health):
        with self.assertRaisesRegex(RuntimeError, "Recording"):
            self.run_install()
        service.assert_called_once_with("is-active")

    def test_invalid_payload(self):
        for name in (".env", "../bad.py", "models/model.pt", "camera.json"):
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as tar:
                tar.addfile(tarfile.TarInfo(name))
            buf.seek(0)
            with tarfile.open(fileobj=buf) as tar, self.assertRaises(ValueError):
                install.stage_files(tar, self.stage)
