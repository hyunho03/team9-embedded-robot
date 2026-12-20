import json
from pathlib import Path
import math
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
import camera_tools


class CameraToolsTests(unittest.TestCase):
    def test_registration_preserves_previous_and_never_keeps_it_active_after_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "config").mkdir()
            directory = root / "attempt"
            directory.mkdir()
            receipt = root / "config" / "camera.checked.json"
            receipt.write_text('{"status":"passed"}', encoding="utf-8")

            def fail(args):
                self.assertFalse(receipt.exists())
                args.output.write_text('{"status":"failed"}', encoding="utf-8")
                return 2

            args = SimpleNamespace(device="0")
            with patch.object(camera_tools, "ROOT", root), patch.object(
                camera_tools.check_camera, "run_check", side_effect=fail,
            ):
                self.assertEqual(camera_tools.run_registration(args, directory), 2)
            self.assertFalse(receipt.exists())
            with (directory / "previous_camera.checked.json").open(encoding="utf-8") as previous:
                self.assertEqual(json.load(previous)["status"], "passed")
            with args.output.open(encoding="utf-8") as attempted:
                self.assertEqual(json.load(attempted)["status"], "failed")

    def test_registration_promotes_the_current_gpu_result(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "config").mkdir()
            directory = root / "attempt"
            directory.mkdir()
            calibration = root / "config" / "camera.json"
            calibration.write_text("example", encoding="utf-8")
            checker = camera_tools.check_camera
            report = {
                "schema": "camera_check_v1", "status": "passed",
                "camera_sha256": checker.sha256(calibration),
                "vision_config_sha256": checker.sha256(checker.VISION_CONFIG),
                "camera_input": checker.camera_input(None, None),
                "inference_device": "cuda:0",
                "measurements": [checker.measurement(pose, pose) for pose in checker.REFERENCES],
            }

            def succeed(args):
                checker.write_receipt(args.output, report)
                return 0

            args = SimpleNamespace(device="0", calibration=calibration, source=None, sensor_id=None)
            with patch.object(camera_tools, "ROOT", root), patch.object(
                checker, "run_check", side_effect=succeed,
            ):
                self.assertEqual(camera_tools.run_registration(args, directory), 0)
            self.assertEqual(checker.validate_receipt(
                root / "config" / "camera.checked.json", calibration, required_device="0",
            )["status"], "passed")

    def test_benchmark_counts_only_fresh_pose_and_restarts_detection_run_after_gap(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            calibration = directory / "camera.json"
            calibration.write_text("example", encoding="utf-8")
            args = SimpleNamespace(device="0", source=None, sensor_id=None, calibration=calibration,
                                   timeout=30)
            rows = [
                {"reason": "ok", "valid": True, "stamp_monotonic_s": 1.0, "cube_accepted": True},
                {"reason": "waiting_for_stable_pose", "valid": False, "stamp_monotonic_s": 1.8,
                 "cube_accepted": True},
                {"reason": "ok", "valid": True, "stamp_monotonic_s": 2.0, "cube_accepted": True},
            ]

            def poses(*_):
                for row in rows:
                    yield {**row, "inference_s": 0.1, "inference_device": "cuda:0"}

            vision = SimpleNamespace(load_calibration=lambda _: (), pose_frames=poses,
                                     StablePose=lambda: SimpleNamespace(status="registered"))
            environment = SimpleNamespace(inference_environment=lambda _: {"requested_device": "0"})
            with patch.dict(sys.modules, {"live_pose": vision, "vision_common": environment}), \
                 patch.object(camera_tools.time, "monotonic", side_effect=[1.0, 1.7, 1.9, 2.1, 2.2]):
                self.assertEqual(camera_tools.benchmark(args, directory), 0)
            with (directory / "summary.json").open(encoding="utf-8") as stream:
                summary = json.load(stream)
            self.assertEqual(summary["valid_fresh_poses"], 1)
            self.assertEqual(summary["longest_contiguous_detection_run"], 2)
            self.assertEqual(summary["gaps_over_0_5_s"], 1)
            self.assertTrue(math.isclose(summary["first_fresh_pose_s"], 1.1))


if __name__ == "__main__":
    unittest.main()
