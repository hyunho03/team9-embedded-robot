"""Replay the two recorded fix3 approaches without a camera or robot."""

import importlib.util
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

# First camera_snapshot and direct_path_checked from each original motion log.
TRIALS = {
    "hover_01": {
        "pose": [0.27276163953853183, 2.6344913824224862e-05, -0.008794857513688603],
        "start": [
            -0.07516505860639641, -1.736466251886546, 1.4266021327336462,
            1.1550875332778878, 1.603009923340495, -0.04295146206079795,
        ],
        "goal": [
            -0.020123573219538476, -0.5072237386921858, 0.8361164726328629,
            0.5254121491693096, -1.547943973676699, 0.42999998234548087,
        ],
        "max_wrist_deg": 2,
    },
    "hover_02": {
        "pose": [0.2996043305792802, 0.003498097490710281, 0.0036477317450815325],
        "start": [
            -0.1564660403643354, -1.7119225592803755, 1.543184672612955,
            1.2517283229146832, 1.4127963056426756, -0.009203884727313847,
        ],
        "goal": [
            -0.031350920379437326, -0.2744116932354496, 0.6482805277938702,
            0.46299475353073577, -1.5507316680967382, 0.42999998234548087,
        ],
        "max_wrist_deg": 12,
    },
}


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "Run with V2 policy environment")
class DirectWristTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from policy_runner import PolicyRunner

        cls.runner = PolicyRunner(APP / "motion_001")
        cls.addClassCleanup(cls.runner.env.close)

    def test_original_orientation_reproduces_logged_goals(self):
        import numpy as np
        from direct_plan import approach_goal

        for name, trial in TRIALS.items():
            with self.subTest(trial=name):
                start = np.array(trial["start"])
                pose = np.array(trial["pose"])
                self.runner.env.initial_joint_positions = start.copy()
                self.runner.env.reset(seed=0, options={"cube_pose": pose})
                goal, _, _ = approach_goal(self.runner, pose, start)
                np.testing.assert_allclose(goal, trial["goal"], rtol=0, atol=1e-6)

    @staticmethod
    def plan_trial(trial, runner):
        from direct_plan import plan

        return plan({"start_rad": trial["start"], "pose": trial["pose"]}, runner)

    def test_prefers_the_wrist_orientation_closest_to_measured_start(self):
        for name, trial in TRIALS.items():
            with self.subTest(trial=name):
                result = self.plan_trial(trial, self.runner)
                self.assertEqual(result["summary"]["orientation"], "reversed")
                wrist_delta = result["goal_rad"][4] - trial["start"][4]
                self.assertLess(abs(math.degrees(wrist_delta)), trial["max_wrist_deg"])

    def test_reversed_descent_avoids_early_contact_and_allows_pickup(self):
        for name, trial in TRIALS.items():
            with self.subTest(trial=name):
                preview = self.plan_trial(trial, self.runner)["summary"]["pickup_preview"]
                self.assertIs(preview["descent_contact"], False)
                self.assertIs(preview["opposed_at_close"], True)
                self.assertGreater(preview["lift_mm"], 15)
                self.assertLess(preview["max_cube_xy_drift_mm"], 2)
                self.assertLess(preview["first_contact_s"]["moving"], preview["first_contact_s"]["fixed"])
                self.assertLess(max(preview["wrist_deg"]) - min(preview["wrist_deg"]), 3)

    def test_rotated_cube_reflects_only_the_face_normal_component(self):
        import numpy as np
        from direct_plan import pickup_targets

        pose = np.array([.30, -.01, math.pi / 6])
        normal = np.array([math.cos(pose[2]), math.sin(pose[2])])
        tangent = np.array([-normal[1], normal[0]])
        original = np.zeros((4, 12))
        original[:, 3:5] = normal
        original[:, 8] = -1
        original[1, :2] = pose[:2] + .006*normal + .002*tangent
        snapshot = original.copy()
        for quarter_turn in (0, math.pi / 2):
            other = pose + [0, 0, quarter_turn]
            pickup = pickup_targets(original, other, True, open_reach=.035, half_size=.0125)
            np.testing.assert_allclose(pickup[1, :2], pose[:2] - .006*normal + .002*tangent)
            np.testing.assert_array_equal(pickup[:, 3:6], -original[:, 3:6])
            np.testing.assert_array_equal(pickup[:, 6:10], original[:, 6:10])
        np.testing.assert_array_equal(original, snapshot)

    def test_unmirrored_reversal_hits_cube_and_falls_back_to_original(self):
        from direct_plan import pickup_targets

        def omit_reflection(targets, pose, reverse, **geometry):
            pickup = pickup_targets(targets, pose, reverse, **geometry)
            pickup[1, :2] = targets[1, :2]
            return pickup

        with patch("direct_plan.pickup_targets", side_effect=omit_reflection):
            result = self.plan_trial(TRIALS["hover_02"], self.runner)
        self.assertEqual(result["summary"]["orientation"], "original")
        self.assertIn("premature cube contact", result["summary"]["rejected_orientations"]["reversed"])

    def test_no_path_returned_when_both_directions_fail(self):
        with patch("direct_plan.checked_hover", side_effect=ValueError("blocked")) as check:
            with self.assertRaisesRegex(ValueError, "No valid hover and pickup path"):
                self.plan_trial(TRIALS["hover_01"], self.runner)
        self.assertEqual(check.call_count, 2)

    def test_tilted_open_pad_clears_board_and_late_contact_can_settle(self):
        import json
        from direct_plan import plan

        start = json.loads((APP / "direct_profile.json").read_bytes())["start_rad"]
        for pose in ([.30, -.045, math.radians(26.565)], [.33, -.06, 0.]):
            with self.subTest(pose=pose):
                summary = plan(dict(start_rad=start, pose=pose), self.runner)["summary"]
                self.assertEqual(summary["orientation"], "reversed")
                preview = summary["pickup_preview"]
                self.assertGreater(preview["height_adjust_mm"][0], preview["height_adjust_mm"][1])
                self.assertGreater(preview["height_adjust_mm"][1], 0)
                self.assertLess(preview["max_cube_xy_drift_mm"], 2)
                self.assertGreater(preview["lift_mm"], 15)

    def test_unadjusted_tilt_is_rejected_at_first_board_contact(self):
        import json
        from direct_plan import pickup_targets, plan

        start = json.loads((APP / "direct_profile.json").read_bytes())["start_rad"]
        request = dict(start_rad=start, pose=[.30, -.045, math.radians(26.565)])

        def omit_height(targets, pose, reverse, **geometry):
            pickup = pickup_targets(targets, pose, reverse, **geometry)
            pickup[:, 2] = targets[:4, 2]
            return pickup

        with patch("direct_plan.pickup_targets", side_effect=omit_height):
            summary = plan(request, self.runner)["summary"]
        self.assertEqual(summary["orientation"], "original")
        self.assertIn("jaw touches board", summary["rejected_orientations"]["reversed"])

    def test_returned_commands_stop_at_open_hover(self):
        import numpy as np
        from direct_plan import hover_trajectory, trajectory

        half_caps = 0.5 * np.array([0.35, 0.35, 0.35, 0.45, 0.55, 0.60])
        for name, trial in TRIALS.items():
            with self.subTest(trial=name):
                result = self.plan_trial(trial, self.runner)
                goal = np.array(result["goal_rad"])
                start = np.array(trial["start"])
                _, expected = hover_trajectory(start, goal, half_caps)
                _, baseline = trajectory(start, goal, half_caps)
                other = [0, 1, 3, 4, 5]
                np.testing.assert_array_equal(expected[:, other], baseline[:, other])
                self.assertLess(expected[0, 2], baseline[0, 2])
                np.testing.assert_array_equal(expected[30:], baseline[30:])
                self.assertEqual(result["summary"]["stage"], "open_hover")
                self.assertAlmostEqual(goal[5], 0.43, places=6)
                np.testing.assert_allclose(result["commands_rad"], expected, rtol=0, atol=1e-10)

    def test_unsupported_start_regression_and_motor_model_restoration(self):
        import numpy as np
        from direct_plan import plan, trajectory, startup_screen, RISE_LIMIT
        case = TRIALS["hover_02"]
        env = self.runner.env
        gain, bias = env.model.actuator_gainprm.copy(), env.model.actuator_biasprm.copy()
        request = dict(start_rad=case["start"], pose=case["pose"], elbow_correction=True)
        result = plan(request, self.runner)
        summary = result["summary"]
        self.assertTrue(summary["fix4_checked"])
        self.assertEqual(summary["trim_checked_rad"], .04)
        self.assertLess(summary["peak_start_rise_rad"], RISE_LIMIT)
        self.assertGreaterEqual(summary["startup_board_mm"], 5.)
        start = np.array(case["start"])
        _, prior = trajectory(start, np.array(result["goal_rad"]), .5*np.array([.35,.35,.35,.45,.55,.60]))
        with self.assertRaisesRegex(ValueError, "Startup elbow rise|jaw gaps"):
            startup_screen(env, case["pose"], start, prior, *env.joint_ranges.T, np.full(6, .08))
        np.testing.assert_array_equal(env.model.actuator_gainprm, gain)
        np.testing.assert_array_equal(env.model.actuator_biasprm, bias)

    def test_unverified_direction_and_implicit_opt_in_rejected(self):
        import numpy as np
        from direct_plan import hover_trajectory, plan
        with self.assertRaisesRegex(ValueError, "direction"):
            hover_trajectory(np.zeros(6), np.full(6, .1), np.ones(6))
        with self.assertRaisesRegex(ValueError, "boolean"):
            plan(dict(start_rad=TRIALS["hover_01"]["start"], elbow_correction="true"), self.runner)
