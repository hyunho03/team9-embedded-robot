"""Exercise the coordinator boundary without starting ROS, a camera or motors."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_jetson as integration
from robot_io import RobotIO


class ConnectorTest(unittest.TestCase):
    def setUp(self):
        self.resources = ExitStack()
        self.addCleanup(self.resources.close)
        self.robot = MagicMock(spec=RobotIO)
        self.robot.read.return_value = [0, -1, 1.25, 0.35, 0, 0.43]
        self.robot.stop.return_value = True
        self.resources.enter_context(patch("robot_io.RobotIO", return_value=self.robot))
        self.vision, self.policy = MagicMock(), MagicMock()
        self.policy.receive.return_value = {"ready": True}
        self.policy.request.return_value = {"cmd_rad": self.robot.read.return_value}
        self.resources.enter_context(patch.object(integration, "JsonProcess",
                                                side_effect=[self.policy, self.vision]))
        folder = Path(self.resources.enter_context(tempfile.TemporaryDirectory()))
        camera_config = folder / "camera.json"
        camera_config.write_text("{}", encoding="utf-8")
        robot_config = folder / "robot.json"
        robot_config.write_text(json.dumps({"commissioning": {
            "camera_config_sha256": hashlib.sha256(camera_config.read_bytes()).hexdigest(),
        }}), encoding="utf-8")
        self.args = SimpleNamespace(mode="preview", source=None, sensor_id=None, device=None,
                                    policy_python="policy", vision_python="vision", robot_config=robot_config,
                                    calibration=camera_config, camera_timeout=2, duration=1, until="approach",
                                    driver_speeds="test", evaluation=False, dry_run=False)

        def prepare(_robot, args, _record):
            args.trial_start = time.monotonic()
            args.trial_deadline = args.trial_start + 30 if args.evaluation else float("inf")

        self.prepare = self.resources.enter_context(
            patch.object(integration, "prepare_robot", side_effect=prepare),
        )
        self.log = io.StringIO()
        self.record = integration.TrialJournal(self.log)

    def setup_camera(self, calibration):
        self.vision.receive.side_effect = lambda timeout: {
            "valid": True, "stamp_monotonic_s": time.monotonic(), "x_m": 0.3, "y_m": -0.02,
            "yaw_rad": 0.2, "calibration_status": calibration,
        }

    def test_camera_and_feedback_get_to_policy_without_publisher(self):
        self.setup_camera("assumed")
        with redirect_stdout(io.StringIO()):
            integration.run(self.args, self.record)
        request = self.policy.request.call_args.args[0]
        self.assertEqual(request["initial_cube_pose"], [0.3, -0.02, 0.2])
        self.assertEqual(request["joints_rad"], self.robot.read.return_value)
        self.robot.arm.assert_not_called()
        self.robot.send.assert_not_called()
        self.assertEqual(json.loads(self.log.getvalue().splitlines()[-1])["reason"], "preview_only")

    def test_unregistered_camera_never_arms(self):
        self.setup_camera("assumed")
        self.args.mode = "drive"
        with self.assertRaisesRegex(ValueError, "registered camera"):
            integration.run(self.args, self.record)
        self.robot.arm.assert_not_called()
        self.robot.send.assert_not_called()

    def test_driver_infeasibility_stops_before_policy_sends(self):
        self.setup_camera("registered")
        self.args.mode = "drive"
        report = {"feasible": False, "first_issue": {"joint": "shoulder_lift"}}
        result = SimpleNamespace(returncode=1, stdout=json.dumps(report))
        with patch.object(integration.subprocess, "run", return_value=result):
            with self.assertRaisesRegex(RuntimeError, "motion blocked by feasibility check"):
                integration.run(self.args, self.record)
        self.prepare.assert_called_once()
        self.robot.arm.assert_not_called()
        self.robot.send.assert_not_called()

    def test_half_speed_uses_same_preflight_and_wall_clock_schedule(self):
        self.args.mode = "drive"
        self.args.half_speed = True
        self.args.duration = .2
        now = [0.]
        def sleep(seconds):
            now[0] += seconds
        self.resources.enter_context(patch.object(integration.time, "monotonic", side_effect=lambda: now[0]))
        self.resources.enter_context(patch.object(integration.time, "sleep", side_effect=sleep))
        self.setup_camera("registered")
        checks = self.resources.enter_context(patch.object(integration.subprocess, "run",
            return_value=SimpleNamespace(returncode=0, stdout='{"feasible":true,"coverage_complete":true}')))
        self.policy.request.return_value = dict(previous_cmd_rad=[0]*6, cmd_rad=[0]*6,
                                                segment=0, servo_fraction=0., planned_duration_s=1.)
        sent = []
        self.robot.send.side_effect = lambda command: sent.append(round(now[0], 3))
        integration.run(self.args, self.record)
        self.assertIn("--half-speed", checks.call_args.args[0])
        self.assertEqual(sent, [0., .048, .096, .1, .148, .196])
        self.assertEqual([call.args[0]["elapsed_s"] for call in self.policy.request.call_args_list], [0., .05])

    def test_evaluation_does_not_send_after_physical_deadline(self):
        self.args.mode = "drive"
        self.args.evaluation = True
        self.args.until = "full"
        self.setup_camera("registered")
        report = {"feasible": True, "coverage_complete": True, "screened_policy_horizon_s": 29.}

        def finish_too_late(*_args, **_kwargs):
            self.args.trial_deadline = time.monotonic() - .01
            return SimpleNamespace(returncode=0, stdout=json.dumps(report))

        with patch.object(integration.subprocess, "run", side_effect=finish_too_late):
            with self.assertRaises(TimeoutError):
                integration.run(self.args, self.record)
        self.policy.request.assert_not_called()
        self.robot.send.assert_not_called()

    def test_lift_stops_before_carry_target_is_sent(self):
        self.args.mode = "drive"
        self.args.until = "lift"
        self.setup_camera("registered")
        self.policy.request.return_value = dict(segment=4, planned_duration_s=37.)
        report = SimpleNamespace(returncode=0, stdout='{"feasible":true,"coverage_complete":true}')
        with patch.object(integration.subprocess, "run", return_value=report) as checks:
            integration.run(self.args, self.record)
        self.assertEqual(checks.call_args.args[0][checks.call_args.args[0].index("--until") + 1], "lift")
        self.robot.send.assert_not_called()
        self.assertEqual(json.loads(self.log.getvalue().splitlines()[-1])["reason"], "before_carry")

    def test_full_run_stops_after_three_fresh_final_goal_samples(self):
        self.args.mode = "drive"
        self.args.until = "full"
        self.setup_camera("registered")
        now = [0.]

        def sleep(seconds):
            now[0] += seconds

        self.robot.feedback_stamp.side_effect = (10, 10, 20, 30)
        q = self.robot.read.return_value
        self.policy.request.return_value = dict(previous_cmd_rad=q, cmd_rad=q, goal_joints_rad=q,
                                                segment=8, servo_fraction=0., planned_duration_s=37.,
                                                is_final_segment=True)
        report = SimpleNamespace(returncode=0, stdout='{"feasible":true,"coverage_complete":true}')
        with patch.object(integration.subprocess, "run", return_value=report), \
                patch.object(integration.time, "monotonic", side_effect=lambda: now[0]), \
                patch.object(integration.time, "sleep", side_effect=sleep):
            integration.run(self.args, self.record)
        self.assertEqual(self.policy.request.call_count, 4)
        self.assertEqual(self.robot.send.call_count, 9)
        finished = json.loads(self.log.getvalue().splitlines()[-1])
        self.assertEqual(finished["reason"], "terminal_target_reached")
        self.assertEqual(finished["physical_success"], "unscored")

    def test_diagnostic_flag_goes_to_policy_and_feasibility(self):
        self.args.mode = "drive"
        self.args.until = "full"
        self.args.half_speed = True
        self.args.diagnostic = True
        self.args.duration = 120
        self.setup_camera("registered")
        report = SimpleNamespace(returncode=1, stdout='{"feasible":false,"first_issue":null}')
        with patch.object(integration.subprocess, "run", return_value=report) as checks, \
                self.assertRaisesRegex(RuntimeError, "blocked"):
            integration.run(self.args, self.record)
        self.assertIn("--diagnostic", integration.JsonProcess.call_args_list[0].args)
        self.assertIn("--diagnostic", checks.call_args.args[0])
        self.assertIn("120", checks.call_args.args[0])
        self.robot.send.assert_not_called()


class TrialLogTest(unittest.TestCase):
    def run_logged(self, extra, runtime=None):
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()):
            with patch.object(integration, "run", side_effect=runtime) as run:
                result = integration.main([*extra, "--log-dir", folder])
            path, = Path(folder).glob("*.jsonl")
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            return result, rows, run

    def test_rejected_invocation_persists_start_and_abort(self):
        result, rows, run = self.run_logged(["drive", "--evaluation"])
        self.assertEqual(result, 1)
        self.assertEqual([row["event"] for row in rows], ["attempt_start", "aborted"])
        self.assertIsNone(rows[-1]["last_measured_joints_rad"])
        self.assertIn("--until full", rows[-1]["reason"])
        run.assert_not_called()

    def test_ctrl_c_keeps_last_feedback_and_command_unscored(self):
        def interrupt(_args, record):
            record("joint_feedback", joints_rad=[0, -.2, .3, 0, 0, .4])
            record("prepare_command", command_rad=[0, -.19, .3, 0, 0, .4])
            record("joint_feedback", joints_rad=[0, -.195, .3, 0, 0, .4])
            raise KeyboardInterrupt

        result, rows, _ = self.run_logged(["drive", "--preparation", "route.json"], interrupt)
        self.assertEqual(result, 130)
        terminal = rows[-1]
        self.assertEqual(terminal["last_event"], "joint_feedback")
        self.assertEqual(terminal["last_measured_joints_rad"][1], -.195)
        self.assertEqual(terminal["last_published_command_rad"][1], -.19)
        self.assertEqual(terminal["physical_success"], "unscored")

    def test_only_full_half_speed_practice_accepts_long_duration(self):
        base = ["drive", "--preparation", "route.json", "--until", "full", "--half-speed", "--duration", "120"]
        result, _, run = self.run_logged(base)
        self.assertEqual(result, 0)
        self.assertTrue(run.call_args.args[0].diagnostic)
        result, rows, run = self.run_logged([*base, "--evaluation"])
        self.assertEqual(result, 1)
        self.assertEqual(rows[-1]["event"], "aborted")
        run.assert_not_called()

    def test_evaluation_hold_cut_short_at_29_seconds_is_an_abort(self):
        def finish_near_deadline(args, record):
            now = [29.]
            args.trial_start = 0.
            with patch.object(integration.time, "monotonic", side_effect=lambda: now[0]), \
                    patch.object(integration.time, "sleep", side_effect=lambda seconds: now.__setitem__(0, now[0] + seconds)):
                integration.complete_post_motion_hold(30., record)

        result, rows, _ = self.run_logged(["drive", "--until", "full", "--evaluation"], finish_near_deadline)
        self.assertEqual(result, 1)
        self.assertEqual([row["event"] for row in rows], ["attempt_start", "post_motion_hold", "aborted"])
        self.assertFalse(rows[-1]["post_motion_recording_complete"])
        self.assertIn("two-second hold", rows[-1]["reason"])


if __name__ == "__main__":
    unittest.main()
