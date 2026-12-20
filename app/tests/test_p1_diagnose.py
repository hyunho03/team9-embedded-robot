"""Offline P1 diagnostics, with no hardware or field archive dependency."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import p1_diagnose as p1


class DiagnosticsTests(unittest.TestCase):
    def sample(self, stamp, x=0.):
        return dict(stream="feedback", valid=True, issues=[], model_rad=[x]*6,
                    receipt_monotonic_ns=int(stamp*1e9))

    def test_recent_feedback_before_snapshot_only(self):
        events = [self.sample(.5, .5), self.sample(.8), self.sample(.9, .001), self.sample(1.1, .5)]
        self.assertEqual(p1.feedback(events, 1., .25), ((.001,)*6, 2))

    def test_reject_motion_stale_invalid_or_unstable(self):
        first = self.sample(.8)
        for last in (self.sample(.4), self.sample(.9, .01), dict(first, valid=False),
                     dict(first, stream="target"), dict(first, issues=["error"])):
            with self.assertRaises(ValueError):
                p1.feedback([first, last], 1., .25)

    def test_timeout_retains_last_reason(self):
        events = [dict(event="camera_wait", reason=r) for r in ("pending", "outside_spawn_range")]
        with self.assertRaisesRegex(ValueError, "outside_spawn_range"):
            p1.observation(events + [dict(event="aborted")])

    def test_failed_yaw_remains_rejected(self):
        frame = dict(event="camera_snapshot", valid=True, inference_device="cuda:0",
                     calibration_status="registered", x_m=.277460213, y_m=.006502558,
                     yaw_rad=-.062878428)
        raw, _ = p1.observation([frame])
        with self.assertRaises(ValueError):
            p1.alignment.to_model(raw)
        model = p1.alignment.to_model([*raw[:2], 0.])
        self.assertAlmostEqual(model[0], .286913579)
        self.assertAlmostEqual(model[1], .043210515)
        self.assertEqual(frame["yaw_rad"], raw[2])

    def test_screen_keeps_floor_and_wrist_limits(self):
        for floor, wrist, expected in ((15.725, 0., False), (29.348, 0., True), (29.348, 1.6, False)):
            screen = p1.alignment.motion_screen(dict(min_jaw_floor_mm=floor), [0.]*6, [wrist]*6)
            self.assertEqual(screen["eligible"], expected)
