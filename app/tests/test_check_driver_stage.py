import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_driver import from_pose, targets_at_send_times


class DriverScreeningStageTest(unittest.TestCase):
    def trajectory(self, until):
        steps = []

        class Environment:
            control_targets = np.zeros(6)
            joint_ranges = np.tile([-1, 1], (6, 1))
            action_scale = 1.0

            def close(self):
                pass

        class Episode:
            done = False
            info = {"success": False}

            def __init__(self, _env, _actor, _seed):
                pass

            def step(self):
                index = len(steps)
                steps.append(index)
                return {"policy_output": np.full(6, index * .005), "actor_task_space": {
                    "policy_servo_fraction": 0.5, "ee_policy_segment": index,
                }}

        actor = SimpleNamespace(ends=[.3])
        success = SimpleNamespace(DEADLINE_SECONDS=30)
        modules = {
            "advanced_pick_place": SimpleNamespace(success=success),
            "advanced_pick_place.control": SimpleNamespace(joint_command=lambda action, *_args: (action, None)),
            "advanced_pick_place.env": SimpleNamespace(AdvancedEnv=Environment),
            "advanced_pick_place.evaluate": SimpleNamespace(Episode=Episode),
            "advanced_pick_place.policy": SimpleNamespace(load_actor=lambda *_args: actor),
            "advanced_pick_place.release": SimpleNamespace(verify=lambda _release: {"policy_file": "policy.npz"}),
        }
        with patch.dict(sys.modules, modules), patch.object(sys, "path", list(sys.path)):
            _, ticks, limit = from_pose((.3, 0., 0.), None, 1., planned_end=True, until=until)
        self.assertEqual(steps, [tick[-1] for tick in ticks])
        return ticks, limit

    def test_partial_screening_preserves_identical_published_targets(self):
        full, full_limit = self.trajectory("full")
        for stage, boundary in (("approach", 2), ("lift", 4)):
            with self.subTest(stage=stage):
                partial, partial_limit = self.trajectory(stage)
                self.assertEqual([tick[-1] for tick in partial], list(range(boundary + 1)))
                self.assertEqual(partial_limit, full_limit)
                times, targets = targets_at_send_times(partial, stage, partial_limit)
                full_times, full_targets = targets_at_send_times(full, stage, full_limit)
                np.testing.assert_array_equal(times, full_times)
                np.testing.assert_array_equal(targets, full_targets)
