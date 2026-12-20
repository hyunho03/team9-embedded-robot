"""No hardware. Validate pose alignment, evidence freshness and isolation."""
import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP/"vision"))
from direct_session import parse_options
from fix7_capture import capture
from session_vision import SessionVision
from session_planner import SessionPlanner


class Clock:
    now = 100.
    def monotonic(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds


class PhotoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.clock = Clock()
        self.rec = Mock(trial_id="current")
        self.cam = APP.parent/"config/camera.json"
        self.robot = Mock(max_age=.25)
        self.robot.read.return_value = [0.]*6
        self.robot.feedback_age.return_value = .01
        self.robot.feedback_stamp.side_effect = [100,200]
        self.planner = Mock()
        points = {k:[280.,0.,65.] for k in ("fixed","moving","grasp","midpoint")}
        self.planner.geometry.return_value = dict(goal=points, measured=points)
        self.vision = Mock()
        self.rig = NS(robot=self.robot,planner=self.planner, vision=self.vision,
                      hashes={self.cam:hashlib.sha256(self.cam.read_bytes()).hexdigest()})
        import cv2
        def jpg(name):
            ok, image = cv2.imencode(".jpg",cv2.imread(str(APP/"examples"/name)))
            self.assertTrue(ok)
            return base64.b64encode(image).decode("ascii")
        self.before = dict(trial_id="current", x_m=.28,y_m=0.,yaw_rad=0.,stamp_monotonic_s=90.,
                           image_size=[640,480],image_jpeg_b64=jpg("camera_cube.png"))
        self.after = dict(trial_id="current",valid=False,reason="no_cube",stamp_monotonic_s=100.1,
                          read_started_monotonic_s=100.09,image_size=[640,480],
                          image_jpeg_b64=jpg("camera_no_cube.png"))
        def photo(*args):
            self.clock.sleep(.15)
            return self.after
        self.vision.after_hold.side_effect = photo

    def run_capture(self):
        result = capture(self.rig,self.rec,self.folder,self.before,[0.]*6,self.cam,self.clock)
        self.robot.arm.assert_not_called()
        self.robot.send.assert_not_called()
        self.robot.stop.assert_not_called()
        self.assertEqual(json.loads((self.folder/"fix7.json").read_bytes()), result)
        return result

    def test_fix7_is_opt_in_and_keeps_dev_default(self):
        opts = parse_options(["--fix7"])
        self.assertEqual((opts.stage,opts.mode),("direct-check","dev"))
        self.assertTrue(opts.fix7 and opts.fix6 and opts.elbow_correction)
        self.assertFalse(parse_options(["--fix6"]).fix7)

    def test_occluded_cube_still_saves_pair_and_comparison(self):
        info = self.run_capture()
        self.assertEqual(info["status"],"saved")
        self.assertEqual(info["sample_offsets_ms"],[-110.,40.])
        self.assertEqual(info["feedback_stamp_ns"],200)
        self.assertEqual(info["after_detection"],"no_cube")
        self.assertNotEqual(info["before_sha256"],info["after_sha256"])
        report=(self.folder/"compare.html").read_text(encoding="utf8")
        for record in (self.before,self.after):
            self.assertIn(record["image_jpeg_b64"],report)
        self.assertNotIn("__FIX7_DATA__",report)
        self.assertEqual(self.rec.call_args_list[-2].args[0],"fix7_post_frame")

    def test_stale_or_cross_trial_frame_rejected(self):
        self.after["trial_id"]="old"
        self.assertEqual(self.run_capture()["status"],"failed")
        self.assertFalse((self.folder/"after.jpg").exists())
        self.planner.geometry.assert_not_called()

    def test_no_photo_on_camera_timeout(self):
        self.vision.after_hold.side_effect=TimeoutError("disconnected")
        self.assertEqual(self.run_capture()["failed_stage"],"camera")
        self.assertFalse((self.folder/"after.jpg").exists())

    def test_missing_feedback_keeps_photo_without_fabricating_model(self):
        self.robot.read.side_effect = TimeoutError("stale")
        # Sync1 waits for feedback first. Model a fresh frame after that wait.
        def fresh_photo(trial_id, earliest, timeout):
            self.clock.sleep(.15)
            return dict(self.after, read_started_monotonic_s=earliest+.01,
                        stamp_monotonic_s=earliest+.02)
        self.vision.after_hold.side_effect = fresh_photo
        info = self.run_capture()
        self.assertEqual(info["failed_stage"], "synchronization")
        self.assertEqual(info["status"],"partial")
        self.assertTrue((self.folder/"after.jpg").is_file())
        self.assertNotIn("model_xyz_mm", info)

    def test_missing_feedback_still_rejects_pre_retry_frame(self):
        self.robot.read.side_effect = TimeoutError("stale")
        info = self.run_capture()
        self.assertEqual((info["status"], info["failed_stage"]), ("failed", "camera"))
        self.assertFalse((self.folder/"after.jpg").exists())
        self.planner.geometry.assert_not_called()

    def test_drift_cannot_pass_time_alignment(self):
        self.robot.read.side_effect=[[0.]*6,[.01]*6]
        self.assertEqual(self.run_capture()["failed_stage"],"synchronization")
        self.planner.geometry.assert_not_called()

    def test_changed_camera_keeps_original_images(self):
        self.rig.hashes[self.cam]="changed"
        self.assertEqual(self.run_capture()["failed_stage"],"calibration")
        self.assertTrue((self.folder/"after.jpg").is_file())

    def test_previous_camera_queue_and_late_frame_are_discarded(self):
        camera=SessionVision("python", self.cam,evidence=True)
        proc=camera._process=Mock()
        proc.proc.poll.return_value=None
        row=dict(self.after,calibration_status="registered",inference_device="cuda:0")
        proc.receive.side_effect=[dict(row, read_started_monotonic_s=99.9),
                                  dict(row,stamp_monotonic_s=100.5), row]
        self.clock.now=100.16
        with patch("session_vision.time",self.clock):
            self.assertEqual(camera.after_hold("current",100.08,1.),row)
        self.assertEqual(proc.receive.call_count,3)

    def test_wrong_trial_geometry_retires_child(self):
        planner=SessionPlanner("python")
        planner.process=Mock()
        planner.process.proc.poll.return_value=None
        planner.metadata={}
        planner.process.request.return_value=dict(event="geometry",trial_id="old")
        with self.assertRaises(RuntimeError):
            planner.geometry("current",[0.]*6,[0.]*6)
        self.assertIsNone(planner.process)

    def test_invalid_detection_stream_includes_jpeg(self):
        import live_pose
        import numpy as np
        image=np.zeros((480,640,3),dtype=np.uint8)
        config=NS(size=[640,480],data=dict(inference=dict(confidence=.5,iou=.5,max_detections=5),
                  training=dict(imgsz=640),camera=dict(source="csi")),path_for=lambda _:"test")
        cam=Mock()
        cam.read.return_value=(True,image)
        source=NS(load_config=Mock(return_value=config),inference_environment=Mock(),load_model=Mock(),
                  open_source=Mock(return_value=cam),sample_frame=lambda img,cfg:img,
                  effective_inference_device=Mock(return_value="cuda:0"))
        args=NS(device="0",source=None,sensor_id=None,max_frames=1,include_frame=True,evidence_frames=True)
        estimator=Mock(data={"size":[640,480]})
        estimator.from_result.side_effect=lambda result,t:dict(valid=False,reason="no_cube",stamp_monotonic_s=t)
        with patch.dict(sys.modules,vision_common=source),patch.object(live_pose,"predict_frame",return_value=NS(orig_img=image)):
            row,=list(live_pose.pose_frames(args,estimator))
        self.assertFalse(row["valid"])
        self.assertTrue(row["image_jpeg_b64"])
        self.assertLessEqual(row["read_started_monotonic_s"],row["stamp_monotonic_s"])
        cam.release.assert_called_once()
