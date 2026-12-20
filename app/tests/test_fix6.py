"""Offline checks for the opt-in fix6 candidate."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import direct_run
import direct_session
from fix6_motion import advance, interpolate, transition
from session_planner import _payload


class Fix6Tests(unittest.TestCase):
    def setUp(self):
        self.path = [[i*.004, 0., 1.-i*.008, 0., 0., i*.002] for i in range(31)]

    def test_opt_in_only(self):
        opts = direct_session.parse_options(["--fix6"])
        self.assertTrue(opts.fix6 and opts.elbow_correction)
        self.assertEqual((opts.stage, opts.mode), ("direct-check", "dev"))
        self.assertFalse(direct_session.parse_options([]).fix6)
        req = dict(pose=[0]*3, start_rad=self.path[0])
        self.assertNotIn("fix6", _payload("test", req))
        self.assertIs(_payload("test", dict(req, fix6=True))["fix6"], True)

    def test_brake_keeps_all_original_waypoints(self):
        out = transition(self.path[0], self.path[1:])
        self.assertEqual(len(out), 36)
        self.assertEqual(out[:12]+out[13:24:2]+out[24:], self.path[1:])
        for step in range(6):
            self.assertEqual(out[12+2*step], interpolate(self.path, 12.5+step))

    def test_linear_progress_on_all_axes(self):
        measured = self.path[1].copy()
        for gap, expected in [(.04, 1.), (.0685, .5), (.08, 0.)]:
            measured[2] = self.path[1][2]+gap
            progress, fraction = advance(self.path, 0., measured)
            self.assertAlmostEqual(fraction, expected)
            self.assertAlmostEqual(progress, expected)
            for q, a, b in zip(interpolate(self.path, progress), *self.path[:2]):
                self.assertAlmostEqual(q, a+(b-a)*expected)
        measured[2] = float("nan")
        with self.assertRaises(ValueError):
            advance(self.path, 0., measured)

    def run_stall(self, stamps, deadline=30.):
        robot = Mock()
        robot.feedback_stamp.side_effect = stamps
        robot.read.return_value = self.path[0]
        now = [0.]
        with patch.object(direct_run, "time") as clock:
            clock.monotonic.side_effect = lambda: now[0]
            clock.sleep.side_effect = lambda t: now.__setitem__(0, now[0]+t)
            with self.assertRaises(TimeoutError):
                direct_run.follow_plan(robot, self.path[1:], self.path[-1], deadline, Mock(),
                                       adaptive_start=self.path[0], start_elbow_rad=1.,
                                       start_elbow_rise_limit_rad=.023)
        return [c.args[0] for c in robot.send.call_args_list]

    def test_stuck_elbow_cannot_progress_to_goal(self):
        sent = self.run_stall(iter(range(100)))
        self.assertGreater(len(sent), 10)
        self.assertLess(max(abs(c[2]-1.) for c in sent), .073)
        self.assertNotIn(self.path[-1], sent)

    def test_repeated_timestamp_does_not_advance(self):
        sent = self.run_stall(iter([1]*100))
        self.assertTrue(sent)
        self.assertTrue(all(c == self.path[1] for c in sent))

    def test_budget_cannot_consume_settling_reserve(self):
        self.assertFalse(self.run_stall(iter(range(100)), deadline=5.))
