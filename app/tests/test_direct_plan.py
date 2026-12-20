"""Direct approach policy and trajectory gates. No device access."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from field_trial import completed_motion, coordinator_command


class DirectCommands(unittest.TestCase):
    def command(self, mode, speed="half", evaluation=False):
        return coordinator_command(["bash", "jetson.sh"], [], APP.parent/"config",
                                   Path("motion"), mode, speed, evaluation)

    def test_no_implicit_motor_output(self):
        self.assertEqual(self.command("direct-check"), ["bash", "jetson.sh", "driver-python",
                         "direct_run.py", "--log-dir", "motion"])
        self.assertEqual(self.command("direct-hover"), self.command("direct-check")+["--execute"])
        with self.assertRaises(ValueError):
            self.command("direct-hover", speed="normal")
        with self.assertRaises(ValueError):
            self.command("direct-hover", evaluation=True)

    def test_dry_receipt_cannot_complete_motor_trial(self):
        result = dict(stage="direct-hover", evaluation=False, drive_exit=0, recorder_exit=0,
                      coordinator_result={"event": "finished", "reason": "direct_dry_run"})
        self.assertFalse(completed_motion(result))
        result["coordinator_result"]["reason"] = "direct_hover_reached"
        self.assertTrue(completed_motion(result))
        result["recorder_exit"] = 1
        self.assertFalse(completed_motion(result))


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "Run with V2 policy environment")
class DirectPlans(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from policy_runner import PolicyRunner
        cls.runner = PolicyRunner(APP/"motion_001")
        cls.q = json.loads((APP/"direct_profile.json").read_bytes())["start_rad"]

    @classmethod
    def tearDownClass(cls):
        cls.runner.env.close()

    def test_never_route_through_ready_or_close(self):
        import numpy as np
        from direct_plan import plan
        from robot_io import PREPARED_RAD
        for pose in [[.3,0,0],[.27,0,0],[.3,-.045,.463648],[.3,.045,-.463648]]:
            with self.subTest(pose=pose):
                result = plan(dict(start_rad=self.q, pose=pose), self.runner)
                path = np.vstack([self.q, result["commands_rad"]])
                self.assertTrue(np.all(np.diff(path[:,5]) >= -1e-9))
                self.assertTrue(np.all(np.max(abs(path-PREPARED_RAD),axis=1) > .02))
                self.assertTrue(np.all(np.abs(np.diff(path,axis=0)) <=
                                       .025*np.array([.35,.35,.35,.45,.55,.6])+1e-9))
                self.assertGreaterEqual(result["summary"]["min_cube_clearance_mm"], 12)
                self.assertGreaterEqual(result["summary"]["min_jaw_floor_mm"], 5)
                self.assertAlmostEqual(path[-1,5], .43, places=6)

    def test_simulation_uses_measured_start_beyond_old_neighborhood(self):
        import numpy as np
        from direct_plan import plan

        measured = self.q.copy()
        measured[0] += .035
        resets = []
        env = self.runner.env
        reset = env.reset

        def record_reset(*args, **kwargs):
            result = reset(*args, **kwargs)
            resets.append(env.joint_positions.copy())
            return result

        with patch.object(env, "reset", side_effect=record_reset):
            plan(dict(start_rad=measured, pose=[.3, 0, 0]), self.runner)
        self.assertGreaterEqual(len(resets), 2)
        for initialized in resets:
            np.testing.assert_array_equal(initialized, measured)

    def test_measured_shoulder_below_hard_limit_is_rejected(self):
        from direct_plan import plan

        for shoulder in (-1.756408, -1.74567):
            measured = self.q.copy()
            measured[1] = shoulder
            with self.subTest(shoulder=shoulder), self.assertRaisesRegex(
                ValueError, rf"Measured start outside limits.*shoulder_lift.*{shoulder}"
            ):
                plan(dict(start_rad=measured, pose=[.3, 0, 0]), self.runner)

    def test_all_zero_feedback_is_not_a_folded_start(self):
        from direct_plan import plan
        with self.assertRaisesRegex(ValueError, "All six measured joints are zero"):
            plan(dict(start_rad=[0] * 6, pose=[.3, 0, 0]), self.runner)

    def test_nonfinite_and_outside_pose(self):
        from direct_plan import plan
        for pose in ([.3, float("nan"), 0], [.35, 0, 0]):
            with self.subTest(pose=pose), self.assertRaises(ValueError):
                plan(dict(start_rad=self.q, pose=pose), self.runner)
