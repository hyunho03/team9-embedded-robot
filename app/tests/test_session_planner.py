"""Verify the persistent planner protocol and repeatability without hardware."""

import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from session_planner import PROTOCOL, SessionPlanner


class SessionPlannerTransportTests(unittest.TestCase):
    def setUp(self):
        spawn = self.enter_fake_child()
        self.child = spawn.return_value
        self.child.proc.pid = 12
        self.child.proc.poll.return_value = None
        self.child.receive.return_value = dict(event="ready", protocol=PROTOCOL, pid=12)
        self.planner = SessionPlanner("policy-python")
        self.addCleanup(self.planner.close)
        self.request = dict(start_rad=[0.] * 6, pose=[.3, 0., 0.])

    def enter_fake_child(self):
        fake = patch("session_planner.JsonProcess")
        self.addCleanup(fake.stop)
        return fake.start()

    def test_single_launch_and_request_isolation(self):
        self.assertEqual(self.planner.start()["pid"], 12)
        self.assertEqual(self.planner.start()["pid"], 12)
        self.child.receive.assert_called_once()
        self.child.request.side_effect = [
            dict(event="planned", trial_id="A", plan={"sequence": [1]}),
            dict(event="rejected", trial_id="B", reason="Out of range"),
            dict(event="planned", trial_id="C", plan={"sequence": [3]}),
        ]
        self.assertEqual(self.planner.plan("A", self.request, 2.), {"sequence": [1]})
        with self.assertRaisesRegex(ValueError, "Out of range"):
            self.planner.plan("B", self.request, 2.)
        self.assertEqual(self.planner.plan("C", self.request, 2.), {"sequence": [3]})
        self.child.close.assert_not_called()
        payload, timeout = self.child.request.call_args.args
        self.assertEqual(payload, {**self.request, "trial_id": "C", "elbow_correction": False})
        self.assertEqual(timeout, 2.)

    def test_stale_reply_retires_process(self):
        self.planner.start()
        self.child.request.return_value = dict(event="planned", trial_id="old", plan={})
        with self.assertRaisesRegex(RuntimeError, "different trial"):
            self.planner.plan("new", self.request, 1.)
        self.child.close.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "has not started"):
            self.planner.plan("different", self.request, 1.)

    def test_timed_out_request_retires_process(self):
        self.planner.start()
        self.child.request.side_effect = TimeoutError("No response")
        with self.assertRaises(TimeoutError):
            self.planner.plan("A", self.request, 1.)
        self.child.close.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "has not started"):
            self.planner.check()

    def test_dead_child_and_invalid_readiness_refuse_plan(self):
        self.child.receive.return_value["pid"] = 123
        with self.assertRaisesRegex(RuntimeError, "Invalid session planner readiness"):
            self.planner.start()
        self.child.close.assert_called_once()
        self.child.receive.return_value["pid"] = 12
        self.planner.start()
        self.child.proc.poll.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "exited"):
            self.planner.plan("A", self.request, 1.)
        self.child.request.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "Run with V2 policy environment")
class SessionPlannerSimulationTests(unittest.TestCase):
    def test_a_b_a_matches_frozen_fix4_with_one_child(self):
        from test_direct_wrist import TRIALS

        reference_path = APP.parents[1] / "fix4_reference.json"
        if reference_path.is_file():
            refs = json.loads(reference_path.read_bytes())
        else:
            from direct_plan import PolicyRunner, plan
            runner = PolicyRunner(APP / "motion_001")
            self.addCleanup(runner.env.close)
            refs = {}
            for name, trial in TRIALS.items():
                request = dict(start_rad=trial["start"], pose=trial["pose"], elbow_correction=True)
                refs[name] = dict(request=request, plan=plan(request, runner))
        planner = SessionPlanner(sys.executable)
        self.addCleanup(planner.close)
        pid = planner.start()["pid"]
        a = refs["hover_01"]
        b = refs["hover_02"]
        a_first = planner.plan("a-first", a["request"], 30.)
        with self.assertRaisesRegex(ValueError, "All six measured joints are zero"):
            planner.plan("bad", {**a["request"], "start_rad": [0.] * 6}, 30.)
        b_result = planner.plan("b", b["request"], 30.)
        a_last = planner.plan("a-last", a["request"], 30.)
        self.assertEqual(a_first, a_last)
        self.assertNotEqual(a_first["commands_rad"], b_result["commands_rad"])
        self.assertEqual(planner.start()["pid"], pid)
        for result, expected in ((a_first, a["plan"]), (b_result, b["plan"])):
            self.assertEqual(result, expected)
