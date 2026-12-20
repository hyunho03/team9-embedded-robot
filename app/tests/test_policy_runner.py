"""Compare the JSONL adapter with recorded motion_001 simulation inputs."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class PolicyRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT / "reference" / "inference_samples.npz", allow_pickle=False) as archive:
            cls.golden = dict(archive.items())

    def run_requests(self, requests, *options):
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "policy_runner.py"), *options],
            input="".join(json.dumps(request) + "\n" for request in requests),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def test_recorded_episode(self):
        obs = self.golden["observations"]
        # A square has four equivalent yaw representations.
        x_m, y_m, sine, cosine = obs[0, 1:5].astype(float)
        pose = [x_m, y_m, np.arctan2(sine, cosine) / 4]
        initial_joints = self.golden["previous_commands"][0].tolist()
        requests = [
            {"elapsed_s": float(row[0]), "initial_cube_pose": pose,
             "joints_rad": initial_joints if index == 0 else row[5:11].tolist()}
            for index, row in enumerate(obs)
        ]
        result = self.run_requests(requests)
        self.assertEqual(result.returncode, 0, result.stdout[-1000:] + result.stderr)
        ready, *outputs = map(json.loads, result.stdout.splitlines())
        self.assertTrue(ready["ready"])
        self.assertEqual(ready["policy_sha256"], self.golden["policy_sha256"].item())
        self.assertEqual(len(outputs), 214)
        for response_key, gold_key, atol, rtol in (
            ("cmd_rad", "commands", 1e-5, 0),
            ("previous_cmd_rad", "previous_commands", 1e-5, 0),
            ("policy_action", "actions", 1e-5, 1e-5),
            ("servo_fraction", "servo_fractions", 1e-7, 0),
            ("segment", "segments", 0, 0),
        ):
            actual = [item[response_key] for item in outputs]
            np.testing.assert_allclose(actual, self.golden[gold_key], atol=atol, rtol=rtol,
                                       err_msg=response_key)
        print("Verified 214 recorded ticks, including commands and learned interpolation.")

    def test_uncalibrated_shoulder_sample_is_rejected(self):
        result = self.run_requests([{
            "elapsed_s": 0,
            "initial_cube_pose": [0.3, 0, 0],
            "joints_rad": [0, -1.750272, 1.25, 0.35, 0, 0.43],
        }])
        self.assertNotEqual(result.returncode, 0)
        ready, error = map(json.loads, result.stdout.splitlines())
        self.assertTrue(ready["ready"])
        self.assertIn("shoulder_lift", error["error"])
        self.assertNotIn("cmd_rad", error)

    def test_extended_clock_is_diagnostic_only(self):
        request = {"elapsed_s": 30.0, "initial_cube_pose": [.3, 0, 0],
                   "joints_rad": [0, -1, 1.25, .35, 0, .43]}
        ordinary = self.run_requests([request])
        self.assertIn("[0, 30)", json.loads(ordinary.stdout.splitlines()[-1])["error"])
        diagnostic = self.run_requests([request], "--diagnostic")
        self.assertIn("Start each episode", json.loads(diagnostic.stdout.splitlines()[-1])["error"])


if __name__ == "__main__":
    unittest.main()
