"""Exercise route binding and preparation timing without ROS or hardware."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import preparation


class FakeRobot:
    home_tolerance = .08

    def __init__(self, start):
        self.joints = start

    def read(self, timeout=.5):
        return self.joints

    def validate_target(self, target):
        pass

    def send(self, command):
        self.joints = command


class PreparationTest(unittest.TestCase):
    def test_real_entry_checks_live_camera_before_torque(self):
        from run_jetson import prepare_robot

        robot = MagicMock()
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(camera_receipt=Path(folder)/"camera.checked.json",
                                   calibration=Path(folder)/"camera.json", source=None, sensor_id=None)
            with self.assertRaises(FileNotFoundError):
                prepare_robot(robot, args, MagicMock())
        robot.arm.assert_not_called()
        robot.send.assert_not_called()

    def test_route_bound_to_calibration_and_driver_file(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            route_path = folder / "route.json"
            mapping = folder / "robot.json"
            speeds = folder / "speeds.json"
            mapping.write_text("{}", encoding="utf-8")
            speeds.write_text(json.dumps({"max_vel_rad_s": dict.fromkeys(preparation.JOINTS, .35),
                                          "control_hz": 30}), encoding="utf-8")
            route = dict(
                robot_config_sha256=hashlib.sha256(mapping.read_bytes()).hexdigest(),
                driver_speeds_sha256=hashlib.sha256(speeds.read_bytes()).hexdigest(),
                start_rad=preparation.PREPARED_RAD, waypoints_rad=[preparation.PREPARED_RAD],
                start_tolerance_rad=.02, speed_fraction=.3, max_duration_s=5,
                verified_on_rig=True, verification_reference="Checked empty path at the rig",
            )
            route_path.write_text(json.dumps(route), encoding="utf-8")
            self.assertEqual(preparation.load_route(route_path, mapping, speeds)[0],
                             preparation.PREPARED_RAD)
            mapping.write_text('{"edited": true}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match robot_config"):
                preparation.load_route(route_path, mapping, speeds)

    def test_preparation_rate_limit_and_deadline(self):
        start = (0.,) * 6
        goal = (.05,) + start[1:]
        robot = FakeRobot(start)
        now = [0.]
        events = []

        def record(event, **fields):
            events.append((event, now[0], fields))

        def sleep(seconds):
            now[0] += seconds

        with patch.object(preparation.time, "monotonic", side_effect=lambda: now[0]), \
                patch.object(preparation.time, "sleep", side_effect=sleep):
            with self.assertRaisesRegex(TimeoutError, "deadline"):
                preparation.move_to_ready(robot, start, [goal], (.1,) * 6, 30, .25, record)
            sends = [fields["command_rad"][0] for event, when, fields in events
                     if event == "prepare_command" and when < .25]
            self.assertLessEqual(max(sends), .025)
            self.assertLess(robot.read()[0], goal[0])


if __name__ == "__main__":
    unittest.main()
