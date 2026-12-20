"""Test the live loop with a fake clock and feedback, without ROS or hardware."""
from pathlib import Path
import json
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import direct_run as direct


GOAL = [0., -.5, .7, .5, 1.5, .43]
START = [*GOAL]
START[direct.ELBOW] = 1.3


class Clock:
    now = 0.

    def monotonic(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


class HoverRig:
    def __init__(self, *, responsive=True):
        self.clock = Clock()
        self.sent = []
        self.responsive = responsive
        self.stamp = 0
        self.robot = Mock()
        self.robot.read.side_effect = self.read
        self.robot.feedback_stamp.side_effect = lambda: self.stamp
        self.robot.feedback_age.return_value = .015
        self.robot.send.side_effect = self.publish

    def read(self, timeout=0.):
        self.stamp += 1
        measured = list(self.sent[-1] if self.sent and self.responsive else GOAL)
        measured[direct.ELBOW] += .045
        return measured

    def publish(self, command, *, before_publish=None):
        if before_publish is not None:
            before_publish(self.read(), self.stamp)
        self.sent.append(list(command))

    def follow(self, record, *, correction=False, rise_limit=.007):
        elbow = direct.ElbowSettle(START, GOAL, ([-2.]*6, [2.]*6, [.08]*6), .35, .25,
                                  enabled=True) if correction else None
        with patch.object(direct, "time", self.clock):
            direct.follow_plan(self.robot, [GOAL], GOAL, 3., record, elbow=elbow,
                               start_elbow_rad=START[direct.ELBOW], start_elbow_rise_limit_rad=rise_limit)


class TestFix4Control(unittest.TestCase):
    def test_field_switch_never_arms_dry_run_or_other_stages(self):
        from field_trial import coordinator_command
        for mode in ("direct-check", "direct-hover"):
            args = coordinator_command([], [], Path("."), Path("."), mode, "half", False,
                                       elbow_correction=True)
            self.assertIn("--elbow-correction", args)
            self.assertEqual("--execute" in args, mode == "direct-hover")
        with self.assertRaises(ValueError):
            coordinator_command([], [], Path("."), Path("."), "full", "half", False,
                                elbow_correction=True)

    def test_wrong_acknowledgement_does_not_release_publisher(self):
        from robot_io import RobotIO
        robot = Mock()
        robot._last_publish_ns = 123
        robot._last_target = GOAL
        robot._to_driver.side_effect = lambda q: q
        response = robot._hold_client.call_async.return_value.result.return_value
        response.success = True
        for stamp, command in [(122, GOAL), (123, START)]:
            response.message = json.dumps(dict(stamp_ns=stamp, command=command))
            with patch("robot_io.time", Clock()), self.assertRaisesRegex(RuntimeError, "different target"):
                RobotIO.hold_settled(robot, GOAL, 3.)
            robot._node.destroy_publisher.assert_not_called()

    def test_opt_in_changes_only_elbow_and_settles_to_nominal(self):
        rig, record = HoverRig(), Mock()
        rig.follow(record, correction=True)
        self.assertLess(rig.sent[-1][2], GOAL[2])
        self.assertLessEqual(GOAL[2]-rig.sent[-1][2], .040)
        self.assertTrue(all(q[:2]+q[3:] == GOAL[:2]+GOAL[3:] for q in rig.sent))
        self.assertTrue(all(q == GOAL for q in rig.sent[:5]))
        settled = [call.kwargs for call in record.call_args_list if call.args == ("direct_settle_feedback",)]
        self.assertEqual(len(settled), len(rig.sent)-1)
        self.assertTrue(all(row["nominal_goal_rad"] == GOAL for row in settled))
        self.assertTrue(all(row["feedback_stamp_ns"] > 0 for row in settled))
        self.assertTrue(all(abs(row["error_rad"][2]) <= .025 for row in settled[-3:]))
        self.assertLess(rig.clock.now, 2.)

    def test_disabled_default_and_nonresponsive_opt_in_fail_independently(self):
        rig = HoverRig()
        with self.assertRaisesRegex(TimeoutError, "did not settle"):
            rig.follow(Mock())
        self.assertTrue(all(q == GOAL for q in rig.sent))
        rig = HoverRig(responsive=False)
        with self.assertRaisesRegex(ValueError, "No measurable"):
            rig.follow(Mock(), correction=True)
        self.assertLess(rig.clock.now, 1.)

    def test_start_guard_runs_before_publishing_and_rechecks_latest_pose(self):
        high = [*START]
        high[2] += .009
        for samples in ([high], [START, high]):
            rig, record = HoverRig(), Mock()
            rig.robot.read.side_effect = samples

            def publish(command, *, before_publish):
                before_publish(rig.robot.read(), 2)
                rig.sent.append(command)

            rig.robot.send.side_effect = publish
            with self.assertRaisesRegex(RuntimeError, "Elbow rose"):
                rig.follow(record)
            self.assertEqual(rig.sent, [])
            self.assertIn("direct_start_guard_rejected", [call.args[0] for call in record.call_args_list])

    def test_guard_certificate_required_with_full_trim_for_opt_in(self):
        valid = dict(fix4_checked=True, start_elbow_rise_limit_rad=.007, trim_checked_rad=.04)
        self.assertEqual(direct.validate_fix4_summary(valid, True), .007)
        for payload in ({}, dict(valid, start_elbow_rise_limit_rad=float("inf")),
                        dict(valid, trim_checked_rad=.0399)):
            with self.assertRaises(ValueError):
                direct.validate_fix4_summary(payload, True)

    def test_check_passes_opt_in_to_planner(self):
        robot = Mock(joints=[(1, 0., -2., 2., .08)]*6)
        profile = {"max_vel_rad_s": dict.fromkeys(direct.JOINTS, .35)}
        summary = dict(fix4_checked=True, start_elbow_rise_limit_rad=.007, trim_checked_rad=.04)
        output = json.dumps(dict(goal_rad=GOAL, commands_rad=[GOAL], period_s=.05, summary=summary))
        with patch.dict(direct.os.environ, {"POLICY_PYTHON": sys.executable}), patch.object(
            direct.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, output, ""),
        ) as planner:
            commands, goal, checked = direct.checked_plan(GOAL, [.3, 0., 0.], robot, profile,
                                                         elbow_correction=True)
        self.assertIs(json.loads(planner.call_args.kwargs["input"])["elbow_correction"], True)
        self.assertEqual((commands, goal, checked), ([GOAL], tuple(GOAL), summary))

    def test_guard_rechecks_deadline_immediately_before_publish(self):
        rig = HoverRig()

        def publish(command, *, before_publish):
            rig.clock.sleep(.051)
            before_publish(rig.read(), rig.stamp)
            rig.sent.append(command)

        rig.robot.send.side_effect = publish
        with self.assertRaisesRegex(TimeoutError, "expired before publishing"):
            rig.follow(Mock())
        self.assertEqual(rig.sent, [])

    def test_hold_observation_is_read_only_and_separate_from_settling(self):
        rig, record = HoverRig(), Mock()
        with patch.object(direct, "time", rig.clock):
            direct.observe_after_hold(rig.robot, GOAL, .19, record)
        rig.robot.send.assert_not_called()
        self.assertLess(rig.clock.now, .19)
        self.assertEqual(record.call_args.args, ("direct_post_hold_status",))
        self.assertEqual(record.call_args.kwargs["status"], "out_of_band")
        self.assertEqual(record.call_args.kwargs["samples"], 3)
