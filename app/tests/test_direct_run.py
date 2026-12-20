"""Exercise direct approach guards with simulated feedback and clock."""

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import direct_run as direct


class Clock:
    def __init__(self):
        self.now = 0.

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class DirectRunTests(unittest.TestCase):
    def test_goal_is_refreshed_at_20_hz_until_three_fresh_matches(self):
        clock = Clock()
        robot = Mock()
        robot.feedback_stamp.side_effect = [1, 2, 2, 3, 4]
        robot.read.return_value = [0.] * 6
        sent = []
        robot.send.side_effect = lambda q: sent.append((clock.now, q))
        goal = [0.] * 6
        with patch.object(direct, "time", clock):
            direct.follow_plan(robot, [goal], goal, 30., Mock())
        self.assertEqual(len(sent), 5)
        self.assertEqual([round(t, 3) for t, _ in sent], [0, .05, .10, .15, .20])
        self.assertTrue(all(target == goal for _, target in sent))

    def test_one_outside_tolerance_sample_restarts_settling_count(self):
        clock = Clock()
        robot = Mock()
        robot.feedback_stamp.side_effect = range(20)
        robot.read.side_effect = [[0.] * 6] * 2 + [[.026] + [0.] * 5] + [[0.] * 6] * 3
        with patch.object(direct, "time", clock):
            direct.follow_plan(robot, [[0.] * 6], [0.] * 6, 30., Mock())
        self.assertEqual(robot.send.call_count, 6)

    def test_settling_without_new_feedback_ends_at_deadline(self):
        clock = Clock()
        robot = Mock()
        robot.feedback_stamp.return_value = 1
        robot.read.return_value = [0.] * 6
        with patch.object(direct, "time", clock), self.assertRaises(TimeoutError):
            direct.follow_plan(robot, [[0.] * 6], [0.] * 6, .137, Mock())
        self.assertEqual(robot.send.call_count, 3)
        self.assertLess(clock.now, .137)

    def test_already_late_does_not_send_anything(self):
        clock = Mock()
        clock.monotonic.side_effect = [0, .10, .10]
        robot = Mock()
        with patch.object(direct, "time", clock), self.assertRaisesRegex(TimeoutError, "Late"):
            direct.follow_plan(robot, [[0.] * 6], [0.] * 6, 30., Mock())
        robot.send.assert_not_called()

    def test_changed_cube_pose_is_rejected(self):
        direct.validate_cube_unchanged([.3, 0, 0], [.301, 0, .017])
        with self.assertRaisesRegex(ValueError, "Cube moved"):
            direct.validate_cube_unchanged([.3, 0, 0], [.303, 0, 0])
        with self.assertRaisesRegex(ValueError, "Cube moved"):
            direct.validate_cube_unchanged([.3, 0, 0], [.3, 0, -.06])

    def test_planned_speed_cannot_exceed_driver_speed(self):
        robot = Mock()
        robot.joints = [(1, 0, -1, 1, .08)] * 6
        goal = [.01] + [0.] * 4 + [.43]
        plan = {"commands_rad": [goal], "goal_rad": goal, "period_s": .05, "summary": {}}
        process = subprocess.CompletedProcess([], 0, json.dumps(plan), "")
        profile = {"max_vel_rad_s": dict.fromkeys(direct.JOINTS, .35)}
        with patch.dict(direct.os.environ, {"POLICY_PYTHON": sys.executable}), patch.object(
            direct.subprocess, "run", return_value=process,
        ), self.assertRaisesRegex(ValueError, "shoulder_pan joint command limit"):
            direct.checked_plan([0.] * 5 + [.43], [.3, 0, 0], robot, profile)

    def test_planner_cannot_close_gripper_midway(self):
        robot = Mock()
        robot.joints = [(1, 0, -1, 1, .08)] * 6
        goal = [0.] * 5 + [.43]
        close = [0.] * 5 + [.425]
        plan = {"commands_rad": [close, goal], "goal_rad": goal, "period_s": .05, "summary": {}}
        process = subprocess.CompletedProcess([], 0, json.dumps(plan), "")
        profile = {"max_vel_rad_s": dict.fromkeys(direct.JOINTS, .35)}
        with patch.dict(direct.os.environ, {"POLICY_PYTHON": sys.executable}), patch.object(
            direct.subprocess, "run", return_value=process,
        ), self.assertRaisesRegex(ValueError, "attempts to close"):
            direct.checked_plan(goal, [.3, 0, 0], robot, profile)

    def test_discovery_waits_for_missing_endpoint_only(self):
        clock = Clock()
        robot = Mock()
        robot.driver_node = "/arm_io"
        robot._endpoint_name.side_effect = lambda ep: ep.name
        endpoint = SimpleNamespace(name=robot.driver_node, topic_type=direct.MESSAGE_TYPE)
        recorder = SimpleNamespace(name="/field_joint_recorder_998", topic_type=direct.MESSAGE_TYPE)
        robot._node.get_publishers_info_by_topic.return_value = [endpoint]
        robot._node.get_subscriptions_info_by_topic.side_effect = [[], [recorder], [endpoint, recorder]]
        robot._node.count_publishers.return_value = 0
        robot._executor.spin_once.side_effect = lambda timeout_sec: clock.sleep(timeout_sec)
        with patch.object(direct, "time", clock):
            direct.wait_for_driver_graph(robot)
        self.assertEqual(robot._executor.spin_once.call_count, 2)
        robot._node.get_subscriptions_info_by_topic.side_effect = None
        robot._node.get_subscriptions_info_by_topic.return_value = [endpoint, endpoint]
        with patch.object(direct, "time", clock), self.assertRaisesRegex(RuntimeError, "Conflicting"):
            direct.wait_for_driver_graph(robot)
        self.assertEqual(robot._executor.spin_once.call_count, 2)

    def graph_fixture(self):
        clock = Clock()
        robot = Mock()
        robot.driver_node = "/arm_io"
        robot._endpoint_name.side_effect = direct.RobotIO._endpoint_name
        unknown = SimpleNamespace(node_namespace="_NODE_NAMESPACE_UNKNOWN_",
                                  node_name="_NODE_NAME_UNKNOWN_", topic_type=direct.MESSAGE_TYPE)
        driver = SimpleNamespace(node_namespace="/", node_name="arm_io", topic_type=direct.MESSAGE_TYPE)
        robot._node.get_publishers_info_by_topic.return_value = [unknown]
        robot._node.get_subscriptions_info_by_topic.return_value = [unknown]
        robot._node.count_publishers.return_value = 0
        robot._executor.spin_once.side_effect = lambda timeout_sec: clock.sleep(timeout_sec)
        return robot, clock, unknown, driver

    def test_unknown_names_wait_for_both_driver_and_recorder(self):
        robot, clock, unknown, driver = self.graph_fixture()
        observer = SimpleNamespace(node_namespace="/", node_name="field_joint_recorder_14",
                                   topic_type=direct.MESSAGE_TYPE)
        robot._node.get_publishers_info_by_topic.side_effect = [[unknown], [driver], [driver]]
        robot._node.get_subscriptions_info_by_topic.side_effect = [
            [unknown], [driver, unknown], [driver, observer]]
        with patch.object(direct, "time", clock):
            direct.wait_for_driver_graph(robot)
        self.assertEqual(robot._executor.spin_once.call_count, 2)

    def test_unresolved_name_is_never_accepted(self):
        robot, clock, _, _ = self.graph_fixture()
        with patch.object(direct, "time", clock), self.assertRaisesRegex(TimeoutError, "UNKNOWN"):
            direct.wait_for_driver_graph(robot)
        self.assertLessEqual(clock.now, 5.01)
        robot.arm.assert_not_called()

    def test_known_conflict_during_discovery_blocks_immediately(self):
        robot, clock, unknown, driver = self.graph_fixture()
        other = SimpleNamespace(node_namespace="/", node_name="other", topic_type=direct.MESSAGE_TYPE)
        for states, targets, publishers in (([driver, unknown], [unknown], 0),
                                            ([unknown], [other, unknown], 0),
                                            ([unknown], [unknown], 1),
                                            ([unknown], [driver, driver, unknown], 0)):
            robot._node.get_publishers_info_by_topic.return_value = states
            robot._node.get_subscriptions_info_by_topic.return_value = targets
            robot._node.count_publishers.return_value = publishers
            with patch.object(direct, "time", clock), self.assertRaisesRegex(RuntimeError, "Conflicting"):
                direct.wait_for_driver_graph(robot)
        robot._executor.spin_once.assert_not_called()

    def test_no_cube_timeout_reports_last_camera_reason(self):
        def missing(vision, args, start, report):
            report("camera_wait", reason="no_cube")
            raise TimeoutError("No response from vision/live_pose.py")
        record = Mock()
        with patch.object(direct, "live_pose", side_effect=missing), self.assertRaisesRegex(TimeoutError, "no_cube"):
            direct.checked_pose(Mock(), Mock(), record)
        record.assert_called_once_with("camera_wait", reason="no_cube")

    def test_cpu_camera_is_rejected_before_planning(self):
        with patch.object(direct, "live_pose", return_value={"inference_device": "cpu"}):
            with self.assertRaisesRegex(ValueError, "cuda:0"):
                direct.checked_pose(Mock(), Mock(), Mock())

    @contextmanager
    def direct_preflight(self, start, *, current=None, execute=False):
        recorded = [-.1595, -1.7411, 1.4005, 1.4251, 1.5723, -.0383]
        pose = [.3, 0, 0]
        camera_frame = {"x_m": .3, "y_m": 0., "yaw_rad": 0., "stamp_monotonic_s": 0.}
        robot = Mock()
        robot.__enter__ = Mock(return_value=robot)
        robot.__exit__ = Mock(return_value=False)
        robot.read.side_effect = [start, start, start if current is None else current]
        robot.joints = [(1, 0., -2., 2., .08)] * 6
        robot.joints[1] = (1, 0., -1.74533, 1.74533, .08)
        robot_io = direct.RobotIO
        robot._to_driver.side_effect = lambda q: robot_io._to_driver(robot, q)
        robot.validate_target.side_effect = lambda q: robot_io.validate_target(robot, q)
        vision = Mock()
        profile = {"config_path": "", "sha256": "", "control_hz": 30,
                   "publish_hz": 20, "max_vel_rad_s": {}}
        robot.verify_driver_profile.return_value = profile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            config = root / "config"
            config.mkdir()
            contents = ["camera.json", "camera.checked.json", "driver.joints.yaml",
                        "driver-speeds.json", "preparation.json"]
            for name in contents:
                (config / name).touch()
            release = root / "app" / "motion_001"
            release.mkdir(parents=True)
            (release / "policy.npz").touch()
            (release.parent / "direct_profile.json").touch()
            empty_digest = direct.digest(config / "camera.json")
            profile["sha256"] = empty_digest
            profile["config_path"] = str(config / "driver.joints.yaml")
            (config / "robot.v1.json").write_text(json.dumps({
                "calibrated": True,
                "commissioning": {
                    "camera_config_sha256": empty_digest, "driver_config_sha256": empty_digest,
                    "policy_sha256": empty_digest,
                },
            }), encoding="utf-8")
            args = SimpleNamespace(execute=execute)
            record = Mock()
            with patch.multiple(direct, ROOT=root, time=Clock(),
                                RobotIO=Mock(return_value=robot), JsonProcess=Mock(return_value=vision),
                                validate_receipt=Mock(), validate_config_pair=Mock(return_value=profile),
                                wait_for_driver_graph=Mock(),
                                load_route=Mock(return_value=(recorded, [], .02, [], 20., 30.)),
                                checked_pose=Mock(side_effect=lambda *_: (pose, camera_frame.copy())),
                                checked_plan=Mock(return_value=([start], start, {}))), patch.object(
                direct.subprocess, "run",
            ), patch.dict(direct.os.environ, {"VISION_PYTHON": sys.executable}):
                yield args, record, robot, pose, profile

    def test_dry_run_plans_from_measured_folded_start_without_arming(self):
        start = [-.0077, -1.740, 1.4143, 1.2548, .0046, .4234]
        current = start.copy()
        current[4] += .004
        with self.direct_preflight(start, current=current) as (args, record, robot, pose, profile):
            direct.run(args, record)
            direct.checked_plan.assert_called_once_with(start, pose, robot, profile, elbow_correction=False)
            self.assertEqual(direct.checked_pose.call_count, 2)
        robot.arm.assert_not_called()
        robot.send.assert_not_called()
        record.assert_called_with("finished", reason="direct_dry_run", motor_output=False)

    def test_out_of_range_measured_shoulder_is_recorded_and_blocks_planning(self):
        start = [-.0077, -1.756408, 1.4143, 1.2548, .0046, .4234]
        with self.direct_preflight(start, execute=True) as (args, record, robot, _, _):
            with self.assertRaisesRegex(ValueError, r"shoulder_lift.*-1\.756"):
                direct.run(args, record)
            direct.checked_plan.assert_not_called()
        record.assert_any_call("joint_feedback", joints_rad=start)
        robot.arm.assert_not_called()
        robot.send.assert_not_called()

    def test_recheck_blocks_arm_if_subtolerance_drift_crosses_shoulder_limit(self):
        start = [-.0077, -1.744, 1.4143, 1.2548, .0046, .4234]
        current = start.copy()
        current[1] -= .003
        with self.direct_preflight(start, current=current, execute=True) as (args, record, robot, _, _):
            with patch.object(direct.sys.stdin, "isatty", return_value=True), patch(
                "builtins.input", return_value="MOVE",
            ), self.assertRaisesRegex(ValueError, r"shoulder_lift.*-1\.747"):
                direct.run(args, record)
        record.assert_any_call("direct_start_recheck", joints_rad=current,
                               planned_start_rad=start, tolerance_rad=.005)
        robot.arm.assert_not_called()
        robot.send.assert_not_called()

    def test_drift_after_planning_blocks_arming(self):
        start = [-.0077, -1.740, 1.4143, 1.2548, .0046, .4234]
        current = start.copy()
        current[4] += .006
        with self.direct_preflight(start, current=current, execute=True) as (args, record, robot, _, _):
            with patch.object(direct.sys.stdin, "isatty", return_value=True), patch(
                "builtins.input", return_value="MOVE",
            ), self.assertRaisesRegex(RuntimeError, r"Robot moved.*wrist_roll"):
                direct.run(args, record)
        record.assert_any_call("direct_start_recheck", joints_rad=current,
                               planned_start_rad=start, tolerance_rad=.005)
        robot.arm.assert_not_called()
        robot.send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
