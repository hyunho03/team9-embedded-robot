import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fit_joint_map as fitter
from robot_io import JOINTS


class JointFitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.config = json.loads((ROOT / "robot.example.json").read_text())
        self.sign = np.array([1, -1, 1, -1, 1, -1])
        self.offset = np.array([.12, -.23, .09, -.01, .13, -.1])

    def make_capture(self, i, position, *, reference=None, deviation=False, stale=False):
        p = self.directory / f"capture_{i}.zip"
        q = np.array(position, dtype=float)
        expected = self.sign * q + self.offset
        meta = dict(schema="field_log_v1", static_reference=True, session_id=f"session_{i}", rig_id="fixture",
                    policy_sha256="abc", driver_config={"sha256":"driver"}, joint_names=list(JOINTS),
                    robot_config=self.config, annotations=dict(reference_source="separate angle fixture",
                         reference_model_joints_rad=expected.tolist() if reference is None else reference))
        events = []
        for k in range(13):
            stamp = 10**9 * (i+1) + k*50_000_000
            measured = q.copy()
            if k == 6 and deviation:
                measured[0] += .1
            events.append(dict(stream="feedback", valid=True, issues=[], driver_rad=measured.tolist(),
                               raw_names=list(JOINTS), raw_position_rad=measured.tolist(), source_stamp_ns=stamp,
                               receipt_ros_ns=stamp + (1_000_000_000 if stale else 1_000_000)))
        with ZipFile(p, "w") as z:
            z.writestr("metadata.json", json.dumps(meta))
            z.writestr("summary.json", '{"status":"completed"}')
            z.writestr("events.jsonl", "\n".join(map(json.dumps, events)))
        return p

    def test_fit_preserves_maps_and_refuses_overwrite(self):
        a,b,c = [self.make_capture(i, [p]*6) for i,p in enumerate((0.,.6,.3))]
        draft = self.directory / "draft.json"
        argv = ["fit", "--train", str(a), str(b), "--holdout", str(c), "--tolerance-rad", ".03",
                "--draft", str(draft)]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(fitter.main(), 0)
            with self.assertRaises(FileExistsError):
                fitter.main()
        result = json.loads(draft.read_text())
        self.assertIs(result["calibrated"], False)
        self.assertEqual(result["home_rad"], self.config["home_rad"])
        self.assertEqual([result["joints"][n]["sign"] for n in JOINTS], self.sign.tolist())
        np.testing.assert_allclose([result["joints"][n]["offset_rad"] for n in JOINTS], self.offset)

    def test_reject_duplicate_capture_even_renamed_and_unchanged_axis(self):
        paths = [self.make_capture(i, [p]*5+[0.]) for i,p in enumerate((0.,.6,.3))]
        a,b,c = map(fitter.read_pose, paths)
        copied = self.directory/"renamed.zip"
        copied.write_bytes(paths[0].read_bytes())
        same = fitter.read_pose(copied)
        same.provenance["session_id"] = "different-id"
        with self.assertRaisesRegex(ValueError, "Repeated recording"):
            fitter.fit([a,b], [same], .02)
        result = fitter.fit([a,b],[c],.02)
        self.assertFalse(result["all_joints_accepted"])
        self.assertIn("insufficient_direction_evidence", result["joints"]["gripper"]["reasons"])

    def test_unseen_pose_and_holdout_residual(self):
        a,b,c = [fitter.read_pose(self.make_capture(i, [p]*6)) for i,p in enumerate((0.,.6,.0))]
        self.assertIn("no_distinct_heldout_joint_pose", fitter.fit([a,b],[c],.03)["joints"]["shoulder_pan"]["reasons"])
        bad = fitter.read_pose(self.make_capture(4, [.3]*6, reference=[.7]*6))
        self.assertIn("holdout_error", fitter.fit([a,b], [bad], .03)["joints"]["gripper"]["reasons"])

    def test_requires_independent_labels_and_steady_fresh_pose(self):
        with self.assertRaisesRegex(ValueError, "inadequate stationary"):
            fitter.read_pose(self.make_capture(1, [0]*6, deviation=True))
        with self.assertRaisesRegex(ValueError, "stale feedback"):
            fitter.read_pose(self.make_capture(2, [0]*6, stale=True))
        with self.assertRaises(ValueError):
            fitter.read_pose(self.make_capture(3, [0]*6, reference=[]))


if __name__ == "__main__":
    unittest.main()
