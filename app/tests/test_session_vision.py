"""Verify trial boundaries with the real stability filter and a simulated camera."""

from collections import deque
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "vision"))
import live_pose
import session_vision


class FakeProcess:
    def __init__(self, rows):
        self.rows = rows
        self.buffered = deque()
        self.proc = Mock()
        self.proc.poll.return_value = None

    def receive(self, timeout):
        if self.buffered:
            return self.buffered.popleft()
        return next(self.rows)

    def close(self):
        self.rows.close()
        self.proc.poll.return_value = 0


class SessionVisionTest(unittest.TestCase):
    def test_a_b_a_uses_one_camera_and_model_with_fresh_windows(self):
        clock = SimpleNamespace(now=10., monotonic=lambda: clock.now, center=100)
        config = SimpleNamespace(
            size=[180, 180],
            data=dict(inference=dict(device="0", confidence=.5, iou=.5, max_detections=5),
                      training=dict(imgsz=180), camera=dict(source="csi")),
            path_for=lambda key: "fake_weights",
        )
        image = np.zeros((180, 180, 3), dtype=np.uint8)
        args = SimpleNamespace(source=None, sensor_id=None, device="0", max_frames=0,
                               include_frame=True)
        camera = Mock()

        def frame():
            clock.now += .02
            return True, image

        camera.read.side_effect = frame
        estimator = live_pose.StablePose(
            dict(size=[180, 180], lens=None, H=[[0, 1, 200], [1, 0, -100], [0, 0, 1]]),
            np.array([(0, 0), (179, 0), (179, 179), (0, 179)], dtype=np.float32),
            "registered",
        )
        estimator.cube_in_workspace = lambda result: ((clock.center, 100, 12, 16, .9), "")
        model = Mock()
        model.predict.side_effect = lambda **opts: [SimpleNamespace(orig_img=image)]
        vision_common = SimpleNamespace(
            load_config=Mock(return_value=config), inference_environment=Mock(),
            load_model=Mock(return_value=model), open_source=Mock(return_value=camera),
            sample_frame=lambda frame, config: frame,
            effective_inference_device=Mock(return_value="cuda:0"),
        )
        with patch.object(live_pose, "time", clock), patch.object(session_vision, "time", clock), \
                patch.object(live_pose.calibration, "angle_mm", return_value=12.), \
                patch.dict(sys.modules, vision_common=vision_common):
            process = FakeProcess(live_pose.pose_frames(args, estimator))
            with patch.object(session_vision, "JsonProcess", return_value=process) as launch:
                vision = session_vision.SessionVision("policy-python", "test-camera.json")
                self.assertEqual(vision.start()["inference_device"], "cuda:0")
                try:
                    results = []
                    record = Mock()
                    for trial_id, center in (("A-1", 100), ("B", 130), ("A-2", 100)):
                        # Model the tail of the previous stream's bounded queue.
                        for _ in range(2):
                            process.buffered.append(next(process.rows))
                        clock.center = center
                        requested_at = clock.now + .001
                        clock.now = requested_at
                        before = camera.read.call_count
                        row = vision.snapshot(trial_id, requested_at, 2., record)
                        self.assertEqual(row["trial_id"], trial_id)
                        self.assertGreaterEqual(row["window_start_monotonic_s"], requested_at)
                        self.assertEqual(camera.read.call_count - before, 15)
                        self.assertTrue(row["image_jpeg_b64"])
                        results.append((row["x_m"], row["y_m"], row["yaw_rad"]))
                    self.assertEqual(results[0], results[2])
                    self.assertAlmostEqual(results[1][1], .03)
                    self.assertNotEqual(results[0], results[1])
                    record.assert_any_call("camera_wait", trial_id="A-2",
                                           reason="waiting_for_fresh_stable_window")
                    launch.assert_called_once()
                    vision_common.load_model.assert_called_once()
                    vision_common.open_source.assert_called_once()
                finally:
                    vision.close()
            camera.release.assert_called_once()
            with self.assertRaisesRegex(RuntimeError, "not running"):
                vision.check()

    def test_start_rejects_cpu_or_unregistered_camera_and_closes_child(self):
        row = dict(stamp_monotonic_s=2., calibration_status="registered", inference_device="cuda:0")
        for invalid in (dict(inference_device="cpu"), dict(calibration_status="assumed")):
            process = Mock()
            process.proc.poll.return_value = None
            process.receive.return_value = dict(row, **invalid)
            with patch.object(session_vision, "JsonProcess", return_value=process):
                vision = session_vision.SessionVision("python", "camera.json")
                with self.assertRaises(ValueError):
                    vision.start()
            process.close.assert_called_once()

    def test_does_not_accept_expired_frame_or_previous_request(self):
        row = dict(stamp_monotonic_s=2., window_start_monotonic_s=1., valid=True,
                   calibration_status="registered", inference_device="cuda:0",
                   image_jpeg_b64="mock")
        process = Mock()
        process.proc.poll.return_value = None
        process.receive.side_effect = [row, row, TimeoutError("No more frames")]
        with patch.object(session_vision, "JsonProcess", return_value=process), \
                patch.object(session_vision.time, "monotonic", return_value=3.):
            vision = session_vision.SessionVision("python", "camera.json")
            vision.start()
            self.addCleanup(vision.close)
            record = Mock()
            with self.assertRaises(TimeoutError):
                vision.snapshot("trial-1", 1., 1., record)
            record.assert_called_once_with("camera_wait", trial_id="trial-1",
                                           reason="waiting_for_fresh_stable_window")
            with self.assertRaisesRegex(ValueError, "new monotonic trial start"):
                vision.snapshot("trial-2", 1., 1., record)
