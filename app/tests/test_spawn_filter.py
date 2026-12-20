"""Check camera workspace selection with a known pixel-to-base transform."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from live_pose import StablePose, predict_frame
import run_jetson


class Tensor(np.ndarray):
    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


class Boxes:
    def __init__(self, entries):
        self.xywh = np.array([entry[:4] for entry in entries], dtype=float).reshape(-1, 4).view(Tensor)
        self.conf = np.array([entry[4] for entry in entries], dtype=float).view(Tensor)
        self.cls = np.array([entry[5] for entry in entries], dtype=int).view(Tensor)

    def __len__(self):
        return len(self.cls)


class SpawnFilterTest(unittest.TestCase):
    cube = (100, 100, 12, 16, .6, 0)
    distractor = (100, 30, 12, 16, .9, 0)

    def setUp(self):
        data = dict(size=[180, 180], H=[[0, 1, 200], [1, 0, -100], [0, 0, 1]], lens=None)
        hull = np.array([(0, 0), (179, 0), (179, 179), (0, 179)], dtype=np.float32)
        self.estimator = StablePose(data, hull, "registered", filter_spawn=True)

    def result(self, *boxes):
        return SimpleNamespace(boxes=Boxes(boxes), orig_img=np.zeros((180, 180, 3), dtype=np.uint8))

    def test_initial_pose_still_needs_15_frames(self):
        frame = self.result(self.distractor, self.cube)
        with patch("live_pose.calibration.angle_mm", return_value=12):
            rows = [self.estimator.from_result(frame, i * .05) for i in range(15)]
        self.assertTrue(all(row["reason"] == "waiting_for_stable_pose" for row in rows[:-1]))
        self.assertTrue(rows[-1]["valid"])
        self.assertEqual((rows[-1]["x_m"], rows[-1]["y_m"]), (.3, 0))

    def test_rejects_ambiguous_or_unusable_candidates(self):
        for entries, expected in [
            ([self.cube, (101, 106, 12, 16, .8, 0)], "multiple_cubes"),
            ([self.distractor], "outside_spawn_range"),
            ([self.cube, (100, 30, 1, 16, .8, 0)], "invalid_box"),
            ([self.cube, (float("nan"), 30, 12, 16, .8, 0)], "invalid_box"),
            ([(200, 100, 12, 16, .9, 0)], "outside_calibrated_grid"),
            ([(100, 100, 12, 16, .9, 1)], "no_cube"),
            ([], "no_cube"),
        ]:
            with self.subTest(expected=expected, entries=entries):
                self.assertEqual(self.estimator.cube_in_workspace(self.result(*entries)), (None, expected))

    def test_assumed_transform_cannot_disambiguate(self):
        self.estimator.status = "assumed"
        self.assertEqual(self.estimator.cube_in_workspace(self.result(self.cube, self.distractor)),
                         (None, "multiple_cubes"))

    def test_default_registered_path_still_rejects_both(self):
        estimator = StablePose(self.estimator.data, self.estimator.hull, "registered")
        self.assertEqual(estimator.cube_in_workspace(self.result(self.cube, self.distractor)),
                         (None, "multiple_cubes"))

    def test_no_cube_retry_preserves_raw_angle_input_and_frame_stamp(self):
        raw = np.zeros((180, 180, 3), np.uint8)
        raw[100, :, 1] = 255
        raw[0, :, 2] = 36
        reference = raw.copy()
        model = Mock()
        tip = (*self.cube[:5], 1)
        model.predict.side_effect = [[self.result(tip)], [self.result(self.cube)]]
        options = dict(conf=.35, iou=.45, device="cpu")
        result = predict_frame(model, raw, options, True)
        first, second = [call.kwargs.copy() for call in model.predict.call_args_list]
        self.assertIs(first.pop("source"), raw)
        filtered = second.pop("source")
        self.assertEqual(first, second)
        self.assertEqual(second, options)
        self.assertTrue(np.array_equal(filtered[0], raw[0]))
        self.assertFalse(filtered[100].any())
        self.assertTrue(np.array_equal(raw, reference))
        self.assertIs(result.orig_img, raw)
        with patch("live_pose.calibration.angle_mm", return_value=12) as angle:
            row = self.estimator.from_result(result, 12.34)
        self.assertEqual(row["stamp_monotonic_s"], 12.34)
        self.assertTrue(row["retried_no_cube"])
        self.assertTrue((angle.call_args.args[1][:, :, 1] == 255).any())

    def test_raw_cube_candidates_never_trigger_retry(self):
        for entries, enabled in [([self.cube], True), ([self.cube, self.distractor], True),
                                 ([self.distractor], True), ([], False)]:
            with self.subTest(entries=entries):
                model = Mock()
                initial = self.result(*entries)
                model.predict.return_value = [initial]
                result = predict_frame(model, initial.orig_img, {}, enabled)
                self.assertFalse(result.retried_no_cube)
                self.assertIs(result, initial)
                self.assertEqual(model.predict.call_count, 1)

    def test_retry_flag_rejected_before_policy_or_robot_in_sample_and_drive(self):
        for mode in ("sample", "drive"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "requires preview"):
                run_jetson.run(SimpleNamespace(mode=mode, retry_scanlines=True), None)

if __name__ == "__main__":
    unittest.main()
