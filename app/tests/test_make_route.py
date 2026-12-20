import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from make_route import build_route, captured_joints
from policy_runner import POLICY_SHA256
from robot_io import JOINTS, PREPARED_RAD


class RouteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.config = json.loads((APP / "robot.example.json").read_text(encoding="utf-8"))
        self.config["calibrated"] = True
        self.config["commissioning"] = {"rig_id": "rig", "driver_config_sha256": "driver"}
        self.config["joints"]["shoulder_pan"].update(sign=-1, offset_rad=.3)
        self.config_file = self.directory / "config.json"
        self.config_file.write_text(json.dumps(self.config), encoding="utf-8")
        self.speeds_file = self.directory / "speeds.json"
        self.speeds_file.write_text((APP / "driver_speeds.course.json").read_text(), encoding="utf-8")
        self.start = self.directory / "start.zip"

    def capture(self, session_id):
        angles = [.1] * 6
        meta = {"schema": "field_log_v1", "joint_names": JOINTS, "policy_sha256": POLICY_SHA256,
                "rig_id": "rig", "driver_config": {"sha256": "driver"}, "session_id": session_id,
                "static_reference": True}
        events = []
        for i in range(15):
            stamp = 10**9 + i * 50_000_000
            events.append({"stream": "feedback", "valid": True, "issues": [], "source_stamp_ns": stamp,
                           "receipt_ros_ns": stamp, "driver_rad": angles, "raw_names": JOINTS,
                           "raw_position_rad": angles, "model_rad": angles})
        return meta, {"status": "completed"}, events

    def test_uses_v1_even_if_capture_model_values_were_draft(self):
        with patch("make_route.read_capture", return_value=self.capture("start")):
            _, route = build_route(self.config_file, self.speeds_file, self.start, [], .02, .25, 20, "Rig notes")
        self.assertAlmostEqual(route["start_rad"][0], .2)
        self.assertEqual(route["waypoints_rad"][-1], list(PREPARED_RAD))
        self.assertTrue(route["verified_on_rig"])

    def test_draft_has_no_verified_flag(self):
        with patch("make_route.read_capture", return_value=self.capture("start")):
            _, route = build_route(self.config_file, self.speeds_file, self.start, [], .02, .25, 20, None)
        self.assertFalse(route["verified_on_rig"])

    def test_rejects_different_driver(self):
        capture = self.capture("start")
        capture[0]["driver_config"]["sha256"] = "different"
        with patch("make_route.read_capture", return_value=capture):
            with self.assertRaisesRegex(ValueError, "differs from the commissioned arm"):
                captured_joints(self.start, self.config)


if __name__ == "__main__":
    unittest.main()
