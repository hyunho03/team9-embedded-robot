"""Exercise promotion with independent synthetic pose evidence and altered inputs."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from commission import commission, verified_identity
from fit_joint_map import Pose
from policy_runner import POLICY_SHA256
from robot_io import JOINTS


class CommissionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.driver = self.directory / "joints.yaml"
        self.driver.write_text("test fixture", encoding="utf-8")
        self.camera = self.directory / "camera.json"
        camera = {
            "frame": "robot",
            "H": np.eye(3).tolist(),
            "uv": [[10 * x, 10 * y] for y in range(3) for x in range(3)],
            "size": [640, 480],
            "lens": None,
            "refs_GIA_mm": [[0, 0], [240, 0], [0, 240]],
            "reference_residual_mm": [0, 0, 0],
        }
        self.camera.write_text(json.dumps(camera), encoding="utf-8")
        self.draft = json.loads((APP / "robot.example.json").read_text(encoding="utf-8"))
        self.limits = {
            name: [row["min_rad"], row["max_rad"]]
            for name, row in self.draft["joints"].items()
        }
        self.signs = np.array([1, -1, 1, -1, 1, -1])
        self.offsets = np.array([0.05, 0.04, -0.1, 0.01, 0, 0.8])
        self.train = [self.pose(0, -0.5), self.pose(1, 0.5)]
        self.holdout = [self.pose(2, 0.)]

    def pose(self, index, angle):
        driver = np.full(6, angle)
        driver[-1] += 0.5
        return Pose(
            driver, self.signs * driver + self.offsets,
            {"robot_config": self.draft, "policy_sha256": POLICY_SHA256, "rig_id": "fixture",
             "driver_config": {"sha256": hashlib.sha256(self.driver.read_bytes()).hexdigest()}},
            {"session_id": str(index), "feedback_sha256": str(index),
             "stamp_interval_ns": [index * 100, index * 100 + 10]},
        )

    def promote(self):
        return commission(self.train, self.holdout, .03, self.driver, self.camera, self.limits)

    def test_promotes_copy_with_evidence(self):
        config = self.promote()
        self.assertTrue(config["calibrated"])
        self.assertFalse(self.draft["calibrated"])
        self.assertEqual([config["joints"][name]["sign"] for name in JOINTS], self.signs.tolist())
        np.testing.assert_allclose([config["joints"][name]["offset_rad"] for name in JOINTS], self.offsets)
        self.assertEqual(config["commissioning"]["rig_id"], "fixture")
        self.assertEqual(config["commissioning"]["camera_config_sha256"],
                         hashlib.sha256(self.camera.read_bytes()).hexdigest())

    def test_rejects_failed_holdout(self):
        self.holdout[0].reference[0] += .1
        with self.assertRaisesRegex(ValueError, "holdout_error"):
            self.promote()

    def test_rejects_changed_driver(self):
        self.driver.write_text("changed fixture", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs from the recorded"):
            self.promote()

    def test_rejects_unreachable_ready_pose(self):
        self.draft["joints"]["elbow_flex"]["max_rad"] = 0.5
        self.limits["elbow_flex"][1] = 0.5
        with self.assertRaisesRegex(ValueError, "elbow_flex ready pose"):
            self.promote()

    def test_rejects_draft_limits_different_from_installed(self):
        self.limits["wrist_flex"][1] -= .1
        with self.assertRaisesRegex(ValueError, "wrist_flex draft limits differ"):
            self.promote()

    def test_retains_exact_installed_limits_within_rounding(self):
        self.limits["wrist_flex"][1] -= 4e-6
        self.assertEqual(self.promote()["joints"]["wrist_flex"]["max_rad"], self.limits["wrist_flex"][1])

    def test_rejects_assumed_camera(self):
        self.camera.write_text('{"frame":"base_link","axis_assumption":true}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "registered from measured"):
            self.promote()

    def test_identity_uses_installed_ranges_without_fitting(self):
        self.driver.write_text("sign: -1\nzero_offset_rad: 0.4\n", encoding="utf-8")
        self.limits["wrist_flex"][1] -= .1
        config = verified_identity("fixture", self.driver, self.camera, self.limits)
        self.assertTrue(config["calibrated"])
        self.assertNotIn("joint_fit", config)
        self.assertEqual(config["commissioning"], {
            "rig_id": "fixture",
            "policy_sha256": POLICY_SHA256,
            "driver_config_sha256": hashlib.sha256(self.driver.read_bytes()).hexdigest(),
            "camera_config_sha256": hashlib.sha256(self.camera.read_bytes()).hexdigest(),
        })
        for name, joint in config["joints"].items():
            self.assertEqual((joint["sign"], joint["offset_rad"]), (1, 0.0))
            self.assertEqual([joint["min_rad"], joint["max_rad"]], self.limits[name])

    def test_identity_requires_driver_limits_to_contain_ready_pose(self):
        self.limits["elbow_flex"][1] = 0.5
        with self.assertRaisesRegex(ValueError, "elbow_flex ready pose"):
            verified_identity("fixture", self.driver, self.camera, self.limits)

    def test_identity_rejects_assumed_camera(self):
        self.camera.write_text('{"frame":"base_link","axis_assumption":true}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "registered from measured"):
            verified_identity("fixture", self.driver, self.camera, self.limits)


if __name__ == "__main__":
    unittest.main()
