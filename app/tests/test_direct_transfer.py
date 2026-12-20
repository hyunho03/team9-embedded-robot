"""Exercise the offline-only continuation and independently check actuator limits."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(APP), str(APP / "tests")]
from test_direct_wrist import TRIALS


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "Requires the policy environment")
class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from policy_runner import PolicyRunner

        cls.runner = PolicyRunner(APP / "motion_001")
        cls.addClassCleanup(cls.runner.env.close)

    def checked_transfer(self, policy, pose, previous, reverse, low, high, steps, limits, tracker):
        from direct_transfer import preview_transfer
        from advanced_pick_place.success import footprint_inside

        env = policy.env
        start = env.data.time
        history = [previous.copy()]
        initial_events = tracker.event_times.copy()
        update = tracker.update

        def observe(sample, dt):
            history.append(env.control_targets)
            return update(sample, dt)

        with patch.object(tracker, "update", new=observe), patch.object(
                env, "reset", side_effect=AssertionError("Unexpected reset after pickup")):
            result = preview_transfer(policy, pose, previous, reverse, low, high, steps, limits, tracker)

        self.assertAlmostEqual(env.data.time - start, (len(history)-1)*env.physics_dt, places=7)
        self.assertTrue(np.all(np.abs(np.diff(history, axis=0)) <= .5 * limits * env.physics_dt + 1e-10))
        self.assertTrue(np.all((np.array(history) >= low) & (np.array(history) <= high)))
        self.assertLess(np.max(np.abs(np.array(history)[:, 4] - previous[4])), np.pi/2)
        self.assertTrue(tracker.success)
        self.assertGreaterEqual(tracker.hold_time, 2.-1e-9)
        self.assertLessEqual(env.data.time, 30.+1e-9)
        self.assertNotIn("drop", tracker.event_times)
        for key in ("grasp", "lift"):
            self.assertEqual(initial_events[key], tracker.event_times[key])
        sequence = [tracker.event_times[k] for k in ("grasp", "lift", "transport", "setdown", "release", "success")]
        self.assertTrue(np.all(np.diff(sequence) > 0))
        final = env.measure()
        self.assertTrue(final["released"] and final["floor_contact"])
        self.assertTrue(footprint_inside(final["cube_pos"], final["cube_rot"], env.cube_half_size))
        return result

    def test_continuous_full_task_keeps_the_hover_only_command_list(self):
        from direct_plan import plan, hover_trajectory

        profile = json.loads((APP / "direct_profile.json").read_bytes())
        edge = dict(start=profile["start_rad"], pose=[.330, .060, np.deg2rad(-44.691)])
        for name, case in {**TRIALS, "far_edge": edge}.items():
            with self.subTest(name=name):
                request = dict(start_rad=case["start"], pose=case["pose"])
                result = plan(request, self.runner, after_lift=self.checked_transfer)
                summary = result["summary"]
                self.assertEqual(summary["stage"], "open_hover")
                self.assertEqual(summary["orientation"], "original" if name == "far_edge" else "reversed")
                self.assertTrue(summary["transfer_preview"]["success"])
                _, hover = hover_trajectory(np.array(case["start"]), np.array(result["goal_rad"]),
                                            .5*np.array([.35, .35, .35, .45, .55, .60]))
                np.testing.assert_array_equal(result["commands_rad"], hover)
                json.dumps(result, allow_nan=False)

    def test_failed_transfer_cannot_retry_a_different_pickup(self):
        from direct_plan import plan

        trial = TRIALS["hover_02"]
        request = dict(start_rad=trial["start"], pose=trial["pose"])
        called = []

        def reject(policy, pose, previous, reverse, *args):
            called.append(reverse)
            raise ValueError("blocked transfer")

        with self.assertRaisesRegex(ValueError, "blocked transfer"):
            plan(request, self.runner, after_lift=reject)
        self.assertEqual(called, [True])

    def test_json_request_cannot_enable_transfer(self):
        from direct_plan import plan

        trial = TRIALS["hover_01"]
        request = dict(start_rad=trial["start"], pose=trial["pose"], after_lift=True)
        self.assertNotIn("transfer_preview", plan(request, self.runner)["summary"])
