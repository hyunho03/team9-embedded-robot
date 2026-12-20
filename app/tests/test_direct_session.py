"""Test the fixed-cube session control boundary without a ROS node."""
from contextlib import ExitStack, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import direct_session as session


class Clock:
    now = 5.

    def monotonic(self):
        return self.now

    def sleep(self, delta):
        self.now += delta


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.stack = stack = ExitStack()
        self.addCleanup(stack.close)
        self.clock = Clock()
        for module in (session, session.direct):
            stack.enter_context(patch.object(module, "time", self.clock))
        stack.enter_context(patch("run_jetson.time", self.clock))
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.prompt = stack.enter_context(patch.object(session, "prompt", return_value="MOVE"))
        self.out = io.StringIO()
        self.log = session.TrialLog(self.out, "one")
        self.vision, self.planner, self.robot = Mock(), Mock(), Mock()
        self.goal = [0., -.5, .7, .5, 1.5, .43]
        self.start = list(self.goal)
        self.start[2] += .008
        self.robot.joints = [(1, 0, -2., 2., .08)]*6
        self.robot.max_age = .25
        self.robot.feedback_age.return_value = 0.
        self.robot.feedback_stamp.side_effect = iter(range(1, 10000))
        self.robot.arm.return_value = self.start
        self.robot.read.side_effect = lambda **_: self.goal if self.robot.send.called else self.start
        self.robot.send.side_effect = lambda cmd, before_publish: before_publish(self.goal, 1)
        self.planner.plan.return_value = dict(
            goal_rad=self.goal, commands_rad=[self.goal], period_s=.05,
            summary=dict(stage="open_hover", speed_fraction=.5, fix4_checked=True,
                         start_elbow_rise_limit_rad=.023, trim_checked_rad=0.))
        self.vision.snapshot.side_effect = lambda tid, *_: dict(
            trial_id=tid, x_m=.3, y_m=.01, yaw_rad=.05, valid=True)
        self.rig = NS(vision=self.vision, planner=self.planner, robot=self.robot, hashes={},
                      running=dict(max_vel_rad_s=dict.fromkeys(session.direct.JOINTS, .35)))
        self.recorder = Mock()

    def request(self, mode="dev", stage="direct-hover"):
        options = session.parse_options([stage, "--mode", mode])
        session.run_request(options, self.rig, self.log, self.recorder, NS(requested_at=self.clock.now))

    def test_dev_waits_for_move_without_expiring_the_fixed_pose(self):
        def approve(_):
            self.clock.sleep(42.)
            return "MOVE"
        self.prompt.side_effect = approve
        self.request()
        self.assertEqual(self.vision.snapshot.call_count, 1)
        self.robot.arm.assert_called_once()
        self.assertEqual(self.log.metrics()["human_wait_s"], 42.)
        self.assertGreaterEqual(self.log.metrics()["approval_to_change_s"], .049)
        self.assertTrue(all(json.loads(s)["trial_id"] == "one" for s in self.out.getvalue().splitlines()))

    def test_demo_uses_start_without_a_second_approval(self):
        self.request("demo")
        self.prompt.assert_not_called()
        self.vision.snapshot.assert_called_once()
        self.assertEqual(self.robot.arm.call_args.kwargs["deadline"], 35.)
        self.assertEqual(self.log.times["approved"], self.log.times["trial_requested"])
        self.assertEqual(self.robot.send.call_count, 4)

    def test_default_and_demo_dry_run_have_no_motor_output(self):
        options = session.parse_options([])
        self.assertEqual((options.mode, options.stage), ("dev", "direct-check"))
        for mode in ("dev", "demo"):
            self.request(mode, "direct-check")
        self.robot.arm.assert_not_called()
        self.robot.send.assert_not_called()
        self.prompt.assert_not_called()

    def test_cancel_discards_plan_and_must_reconfirm(self):
        self.prompt.side_effect = ["", "MOVE"]
        with self.assertRaisesRegex(ValueError, "cancelled"):
            self.request()
        self.robot.arm.assert_not_called()
        self.robot.send.assert_not_called()
        self.log = session.TrialLog(io.StringIO(), "two")
        self.request()
        self.assertEqual(self.planner.plan.call_count, 2)
        self.assertEqual(self.prompt.call_count, 2)
        self.robot.arm.assert_called_once()

    def test_joint_drift_disconnection_and_stale_data_never_arm(self):
        for sample in (self.goal, TimeoutError("disconnected"), self.start):
            self.robot.read.side_effect = [self.start, sample]
            if sample is self.start:
                self.robot.feedback_age.return_value = .3
                self.robot.read.side_effect = lambda **_: self.start
            with self.assertRaises((RuntimeError, TimeoutError)):
                self.request()
        self.robot.arm.assert_not_called()
        self.robot.send.assert_not_called()

    def test_detection_failure_or_wrong_id_cannot_reach_approval(self):
        for bad in (TimeoutError("no cube"), dict(trial_id="old")):
            self.vision.snapshot.side_effect = [bad]
            with self.assertRaises((RuntimeError, TimeoutError)):
                self.request()
        self.planner.plan.assert_not_called()
        self.prompt.assert_not_called()
        self.robot.send.assert_not_called()

    def test_demo_plan_time_is_part_of_the_deadline(self):
        def slow(*args):
            self.clock.sleep(29.)
            return self.planner.plan.return_value
        self.planner.plan.side_effect = slow
        with self.assertRaisesRegex(TimeoutError, "Insufficient"):
            self.request("demo")
        self.robot.arm.assert_not_called()
        self.robot.send.assert_not_called()

    def test_configuration_or_process_change_during_approval_fails_closed(self):
        self.rig.hashes = {Path(__file__): "changed"}
        with self.assertRaisesRegex(RuntimeError, "configuration changed"):
            self.request()
        self.rig.hashes = {}
        self.planner.check.side_effect = [None, None, RuntimeError("exited")]
        with self.assertRaisesRegex(RuntimeError, "exited"):
            self.request()
        self.robot.arm.assert_not_called()
        self.robot.send.assert_not_called()

    def test_one_session_reuses_services_and_separates_trial_files(self):
        folder = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.prompt.side_effect = ["START", "START", "QUIT"]
        self.stack.enter_context(patch.dict(os.environ, POLICY_PYTHON="fake", VISION_PYTHON="fake"))
        self.stack.enter_context(patch.object(session.direct, "preflight_config", return_value=({}, {})))
        self.stack.enter_context(patch.object(session.direct, "verify_driver", return_value=self.rig.running))
        self.stack.enter_context(patch.object(session.direct, "digest", return_value="unchanged"))
        robot_cls = self.stack.enter_context(patch.object(session, "RobotIO"))
        robot_cls.return_value.__enter__.return_value = self.robot
        self.vision.start.return_value = dict(pid=1)
        self.planner.start.return_value = dict(pid=2)
        self.stack.enter_context(patch.object(session, "SessionVision", return_value=self.vision))
        self.stack.enter_context(patch.object(session, "SessionPlanner", return_value=self.planner))
        recorder = self.stack.enter_context(patch.object(session, "SessionRecorder"))
        recorder.return_value.start.return_value = {}
        recorder.return_value.close.return_value = dict(recorder_exit=0, field_archives=["trial.zip"])
        session.run_session(session.parse_options([]), folder, io.StringIO())
        self.vision.start.assert_called_once()
        self.planner.start.assert_called_once()
        self.vision.close.assert_called_once()
        self.planner.close.assert_called_once()
        self.robot.send.assert_not_called()
        logs = sorted(folder.glob("trial_*/motion/direct.jsonl"))
        self.assertEqual(len(logs), 2)
        ids = []
        for path in logs:
            rows = list(map(json.loads, path.read_text().splitlines()))
            self.assertEqual(rows[0]["event"], "attempt_start")
            self.assertEqual(rows[-1]["reason"], "direct_dry_run")
            ids.append(rows[0]["trial_id"])
        self.assertNotEqual(*ids)
