import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision import check_camera


class CameraCheckTests(unittest.TestCase):
    def test_receipt_requires_matching_calibration_source_and_measurements(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calibration = root / "camera.json"
            calibration.write_text("calibration", encoding="utf-8")
            receipt = root / "check.json"
            measurements = [check_camera.measurement(row, row) for row in check_camera.REFERENCES]
            report = {
                "schema": "camera_check_v1", "status": "passed",
                "camera_sha256": check_camera.sha256(calibration),
                "vision_config_sha256": check_camera.sha256(check_camera.VISION_CONFIG),
                "camera_input": check_camera.camera_input(None, None),
                "measurements": measurements,
            }
            check_camera.write_receipt(receipt, report)
            self.assertEqual(check_camera.validate_receipt(receipt, calibration)["status"], "passed")
            with self.assertRaisesRegex(ValueError, "must have run on cuda:0"):
                check_camera.validate_receipt(receipt, calibration, required_device="0")
            report["inference_device"] = "cuda:0"
            check_camera.write_receipt(receipt, report)
            self.assertEqual(check_camera.validate_receipt(
                receipt, calibration, required_device="0",
            )["status"], "passed")
            with self.assertRaisesRegex(ValueError, "different calibration or camera input"):
                check_camera.validate_receipt(receipt, calibration, sensor_id=1)
            calibration.write_text("revised", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different calibration or camera input"):
                check_camera.validate_receipt(receipt, calibration)
            calibration.write_text("calibration", encoding="utf-8")
            position = check_camera.REFERENCES[1]
            measurements[1]["observed_xy_mm_yaw_deg"] = [position[0], position[1], -position[2]]
            check_camera.write_receipt(receipt, report)
            with self.assertRaisesRegex(ValueError, "invalid measurement"):
                check_camera.validate_receipt(receipt, calibration)

    def test_error_respects_square_symmetry_and_uses_xy_distance(self):
        reference = check_camera.REFERENCES[1]
        x, y, yaw = reference
        row = check_camera.measurement(reference, [x + 6, y + 6, yaw + 89])
        self.assertAlmostEqual(row["yaw_error_deg"], 1.0)
        self.assertAlmostEqual(row["xy_error_mm"], math.hypot(6, 6))
        self.assertFalse(row["passed"])

    @patch.object(check_camera.time, "monotonic", side_effect=[100.0, 100.2, 100.5])
    def test_pose_window_must_follow_placement(self, _):
        stale = {"reason": "ok", "valid": True, "window_start_monotonic_s": 99.9,
                 "stamp_monotonic_s": 100.1}
        fresh = {"reason": "ok", "valid": True, "window_start_monotonic_s": 100.1,
                 "stamp_monotonic_s": 100.4}
        self.assertIs(check_camera.collect_frame(iter([stale, fresh]), 10, {}), fresh)

    def test_partial_progress_is_saved_on_interrupt(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "receipt.json"

            def interrupt(args, report):
                report["measurements"].append({"last_camera_status": "no_cube"})
                raise KeyboardInterrupt

            with patch.object(check_camera, "check_placements", side_effect=interrupt), patch.object(
                sys, "argv", ["check_camera.py", "--calibration", "camera.json", "--output", str(output)]
            ):
                self.assertEqual(check_camera.main(), 130)
            recorded = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(recorded["status"], "interrupted")
            self.assertEqual(recorded["measurements"][0]["last_camera_status"], "no_cube")


if __name__ == "__main__":
    unittest.main()
