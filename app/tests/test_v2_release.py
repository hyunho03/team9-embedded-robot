"""Hardware-free regressions for the V2 distribution and field coordinator."""
import hashlib
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bootstrap"))
from check_gpu_receipt import check


class ReleaseChecks(unittest.TestCase):
    def test_python310_policy_digest(self):
        import runpy
        from unittest.mock import patch

        release = ROOT / "app/motion_001"
        namespace = runpy.run_path(str(release / "advanced_pick_place/release.py"))
        policy = release / "policy.npz"
        with patch.object(hashlib, "file_digest", None, create=True):
            self.assertEqual(namespace["sha256"](policy), hashlib.sha256(policy.read_bytes()).hexdigest())

    def test_stale_verification_is_not_a_gpu_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / ".runtime/vision/gpu-verified.json"
            file.parent.mkdir(parents=True)
            model = root / "app/vision/week07_vision_control/models/advanced_new.pt"
            model.parent.mkdir(parents=True)
            config = root / "app/vision/advanced_new.yaml"
            config.write_bytes(b"fixed")
            model.write_bytes(b"original")
            receipt = dict(device="0", cuda_tensor=True, cuda_nms=True, yolo_cuda_inference=True,
                           model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                           vision_config_sha256=hashlib.sha256(config.read_bytes()).hexdigest())
            file.write_text(json.dumps(receipt))
            check(root)
            file.write_text(json.dumps({**receipt, "cuda_nms": False}))
            with self.assertRaises(ValueError):
                check(root)
            file.write_text(json.dumps(receipt))
            model.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                check(root)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Jetson Bash launcher")
    def test_launcher_stops_before_ros_and_logs_preflight_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app").mkdir()
            for filename in ("jetson.sh", "app/field_trial.py", "app/motion_stage.py"):
                shutil.copyfile(ROOT / filename, root / filename)
            def run(*args):
                return subprocess.run(["bash", "jetson.sh", *args], cwd=root, text=True,
                                      stdin=subprocess.DEVNULL, capture_output=True, timeout=5)
            self.assertNotEqual(run("drive").returncode, 0)
            self.assertNotEqual(run("select-week6").returncode, 0)
            result = run("trial", "prepare")
            self.assertNotEqual(result.returncode, 0)
            attempt, = (root / "logs").glob("trial_prepare_*/attempt.json")
            row = json.loads(attempt.read_text())
            self.assertEqual(row["status"], "failed")
            self.assertFalse(row["coordinator_started"])
            self.assertIn("interactive", row["error"])

    @unittest.skipUnless(os.name == "posix", "Bash scripts")
    def test_shell_syntax(self):
        for path in (ROOT / "jetson.sh", *(ROOT / "bootstrap").glob("*.sh")):
            subprocess.run(["bash", "-n", str(path)], check=True)
