import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_jetson import JsonProcess


@unittest.skipUnless(os.name == "posix", "Jetson uses POSIX file descriptors")
class ReplyChannelTests(unittest.TestCase):
    def worker(self, directory, response):
        script = Path(directory) / "worker.py"
        script.write_text(
            "import os\n"
            "os.write(1, b'GST_ARGUS: startup\\n')\n"
            f"os.write(int(os.environ['JETSON_JSON_REPLY_FD']), {response!r})\n",
            encoding="utf-8",
        )
        proc = JsonProcess(sys.executable, str(script))
        self.addCleanup(proc.close)
        return proc

    def test_native_log_and_blank_stdout_do_not_enter_json(self):
        with tempfile.TemporaryDirectory() as directory:
            # Runs at interpreter startup, before the worker has a chance to redirect stdout.
            Path(directory, "sitecustomize.py").write_text("import os\nos.write(1,b'\\n')\n")
            with patch.dict(os.environ, PYTHONPATH=directory):
                proc = self.worker(directory, b'{"valid":true}\n')
            self.assertEqual(proc.receive(5), {"valid": True})

    def test_invalid_protocol_data_identifies_its_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            proc = self.worker(directory, b'bad\n')
            with self.assertRaisesRegex(ValueError, r"worker\.py: invalid JSON reply"):
                proc.receive(5)


if __name__ == "__main__":
    unittest.main()
