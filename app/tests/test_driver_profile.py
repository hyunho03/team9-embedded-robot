"""Test profile staging and motion guards without ROS or serial hardware."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from driver_profile import create_week6, read_yaml, validate_config_pair
from make_route import build_route
from preparation import minimum_nominal_move_s
from robot_io import JOINTS, RobotIO


class DriverProfileTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.workspace = Path(workspace.name)
        self.baseline = APP.parent / "config"

    def test_candidate_changes_only_speed_fields_and_driver_fingerprint(self):
        output = self.workspace / "week6"
        profile = create_week6(self.baseline, output, sys.executable)
        baseline_driver = read_yaml(self.baseline / "driver.joints.yaml")
        candidate_driver = read_yaml(output / "driver.joints.yaml")
        self.assertEqual({key for key in baseline_driver if baseline_driver[key] != candidate_driver[key]},
                         {"control_hz", "publish_hz", "max_vel_rad_s"})
        self.assertEqual(set(baseline_driver), set(candidate_driver))
        self.assertEqual(profile["preparation_speed_fraction"], .06)
        self.assertEqual(profile["control_hz"], 100.)
        self.assertEqual(profile["publish_hz"], 50.)
        original = json.loads((self.baseline / "robot.v1.json").read_text(encoding="utf-8"))
        registered = json.loads((output / "robot.v1.json").read_text(encoding="utf-8"))
        original["commissioning"]["driver_config_sha256"] = profile["sha256"]
        self.assertEqual(registered, original)
        self.assertEqual((output / "camera.json").read_bytes(), (self.baseline / "camera.json").read_bytes())
        self.assertFalse((output / "preparation.json").exists())
        with self.assertRaises(FileExistsError):
            create_week6(self.baseline, output, sys.executable)

    def test_config_mismatch_blocks_validation(self):
        speeds_path = self.workspace / "driver-speeds.json"
        speeds = json.loads((self.baseline / speeds_path.name).read_text(encoding="utf-8"))
        speeds["max_vel_rad_s"]["elbow_flex"] += .01
        speeds_path.write_text(json.dumps(speeds), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "YAML and speed JSON disagree"):
            validate_config_pair(self.baseline / "driver.joints.yaml", speeds_path)

    def test_nominal_time_covers_each_waypoint(self):
        self.assertAlmostEqual(minimum_nominal_move_s([0, 0], [[1, .5], [0, 2]], [1., 1.]), 2.5)

    def test_week6_route_uses_conservative_default_fraction(self):
        path = self.workspace / "driver-speeds.json"
        caps = {name: 1. for name in JOINTS}
        path.write_text(json.dumps({"profile": "week6", "max_vel_rad_s": caps}), encoding="utf-8")
        with patch("make_route.captured_joints", return_value=([0., -1., 1.25, .35, .3, .43], "run")):
            _, route = build_route(self.baseline / "robot.v1.json", path, self.workspace / "start.zip",
                                   [], .02, None, 20., "observed physical clearance")
        self.assertEqual(route["speed_fraction"], .06)
        self.assertEqual(route["minimum_nominal_move_s"], 5.)

    def test_running_driver_report_checks_returned_fingerprint(self):
        profile = {"schema": "running_driver_profile_v1", "joint_names": list(JOINTS), "sha256": "a" * 64}
        message = SimpleNamespace(type=4, string_value=json.dumps(profile))
        future = Mock()
        future.done.return_value = True
        future.result.return_value = SimpleNamespace(values=[message])
        driver = RobotIO.__new__(RobotIO)
        driver._driver_sha256 = profile["sha256"]
        driver._publisher = None
        driver.driver_node = "/arm_io"
        driver._check_graph = Mock()
        driver._node = Mock()
        driver._node.create_client.return_value.call_async.return_value = future
        msg = ModuleType("rcl_interfaces.msg")
        msg.ParameterType = SimpleNamespace(PARAMETER_STRING=4)
        srv = ModuleType("rcl_interfaces.srv")
        srv.GetParameters = SimpleNamespace(Request=SimpleNamespace)
        with patch.dict(sys.modules, {"rcl_interfaces": ModuleType("rcl_interfaces"),
                                      "rcl_interfaces.msg": msg, "rcl_interfaces.srv": srv}), patch.dict(
            os.environ, {"JETSON_CUBE_DRIVER_CONFIG": ""}
        ):
            self.assertEqual(driver.verify_driver_profile(), profile)
            message.string_value = json.dumps({**profile, "sha256": "b" * 64})
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                driver.verify_driver_profile()
        self.assertEqual(driver._node.destroy_client.call_count, 2)

    def test_arm_refuses_mismatching_driver_before_publisher_or_torque(self):
        driver = RobotIO.__new__(RobotIO)
        driver.motion_enabled = True
        driver._publisher = None
        driver.home = [0.] * 6
        driver.home_tolerance = .025
        driver.read = Mock(return_value=list(driver.home))
        driver._to_driver = Mock()
        driver._node = Mock()
        driver._enable_torque = Mock()
        driver.verify_driver_profile = Mock(side_effect=RuntimeError("different driver"))
        with self.assertRaisesRegex(RuntimeError, "different driver"):
            driver.arm()
        driver._node.create_publisher.assert_not_called()
        driver._enable_torque.assert_not_called()


if __name__ == "__main__":
    unittest.main()
