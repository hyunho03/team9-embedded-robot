from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_field import JOINTS, ROOT, analyze, main, read_attempt, read_capture


class Geometry:
    policy_sha256 = "test"
    limits = np.array([[-1., 1.]] * 6)

    def height(self, q):
        return 20. + q[0]

    def close(self):
        pass


def row(stream, t, value=0., valid=True):
    stamp = 1_000_000_000 + round(t * 1e9)
    return dict(stream=stream, valid=valid, issues=[] if valid else ["bad"],
                source_stamp_ns=stamp, receipt_monotonic_ns=2_000_000_000 + stamp, receipt_ros_ns=stamp,
                model_rad=[value]*6, driver_rad=[value]*6)


class FieldAnalysis(unittest.TestCase):
    def setUp(self):
        self.metadata = dict(schema="field_log_v1", joint_names=list(JOINTS), static_reference=True,
                             policy_sha256="test", robot_config=json.loads((ROOT/"robot.example.json").read_text()),
                             annotations=dict(tip_gap_mm=0., reference_model_joints_rad=[0.]*6))

    def test_stable_reference_and_unclamped_fk(self):
        report = analyze(self.metadata, [row("feedback", i/10, 1.2) for i in range(7)], Geometry())
        self.assertAlmostEqual(report["physical_comparison"]["model_minus_measured_tip_gap_mm"], 21.2)
        self.assertEqual(report["geometry"]["rows_outside_limits"], 7)
        self.assertEqual(report["physical_comparison"]["mapped_minus_reference_rad"], [1.2]*6)
        self.assertIsNone(report["target_minus_feedback_rad"])

    def test_missing_or_moving_reference(self):
        moving = [row("feedback", i/10, i/100) for i in range(7)]
        report = analyze(self.metadata, moving, Geometry())
        self.assertEqual(report["physical_comparison"], {"status":"insufficient_stationary_feedback"})
        self.metadata["static_reference"] = False
        self.assertEqual(analyze(self.metadata, moving, Geometry())["physical_comparison"]["status"],
                         "no_declared_stationary_reference")

    def test_target_pairing_reset_and_age(self):
        events = [row("feedback", 0), row("target", .1, .7), row("feedback", .11, .5),
                  row("feedback", .5), row("target", .51), row("target", .52, valid=False),
                  row("feedback", .53)]
        report = analyze(self.metadata, events, Geometry())
        self.assertEqual(report["paired_feedback_rows"], 1)
        np.testing.assert_allclose(report["target_minus_feedback_rad"]["rmse"], [.2]*6)

    def test_zip_directory_agree_and_no_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            for name,data in [("metadata.json", self.metadata), ("summary.json", {}), ("events.jsonl", row("feedback",0))]:
                (folder/name).write_text(json.dumps(data))
            path=folder/"cap.zip"
            with ZipFile(path,"w") as z:
                for name in ("metadata.json","events.jsonl","summary.json"):
                    z.write(folder/name,"field_trial/"+name)
                z.writestr("../../ignore", "not an input")
            self.assertEqual(read_capture(folder),read_capture(path))

    def test_failed_attempt_with_no_samples_is_linked_by_archive_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            capture = folder / "copied.zip"
            with ZipFile(capture, "w") as archive:
                archive.writestr("field_trial/metadata.json", json.dumps(self.metadata))
                archive.writestr("field_trial/summary.json", json.dumps({
                    "trial_logs": [{"path": "trial_logs/motion.jsonl"}],
                }))
                archive.writestr("field_trial/events.jsonl", "")
                archive.writestr("field_trial/trial_logs/motion.jsonl", json.dumps({
                    "event": "aborted", "last_event": "tick", "error_type": "TimeoutError",
                    "last_measured_joints_rad": [.1] * 6, "last_published_command_rad": [.2] * 6,
                }))
            attempt = folder / "attempt.json"
            digest = hashlib.sha256(capture.read_bytes()).hexdigest()
            attempt.write_text(json.dumps({
                "field_archive_sha256": {"field_original.zip": digest},
                "stage": "lift", "status": "failed", "drive_exit": 1, "recorder_exit": 0,
                "coordinator_result": {"event": "aborted", "reason": "Motion timeout"},
                "observation": {"outcome": "failure", "failure_stage": "close",
                                "miss_base_mm": {"dx": 5, "dy": -3}, "note": "missed the cube"},
            }), encoding="utf-8")
            stdout = io.StringIO()
            with patch("analyze_field.FrozenGeometry", Geometry), patch.object(sys, "argv", ["analysis", str(capture)]), \
                    redirect_stdout(stdout):
                main()
            report = json.loads(stdout.getvalue())
            self.assertIsNone(report["geometry"])
            self.assertEqual(report["physical_comparison"], {"status": "no_usable_feedback"})
            self.assertEqual(report["operator_annotations"]["outcome"], "failure")
            self.assertEqual(report["operator_annotations"]["miss_base_mm"], {"dx": 5, "dy": -3})
            self.assertEqual(report["field_attempt"]["coordinator_result"]["event"], "aborted")
            terminal = report["coordinator_trials"]["motion.jsonl"]["timeline"][-1]
            self.assertEqual(terminal["last_measured_joints_rad"], [.1] * 6)
            self.assertEqual(terminal["last_published_command_rad"], [.2] * 6)
            with ZipFile(capture, "a") as archive:
                archive.writestr("unrelated", "file changes after record")
            self.assertIsNone(read_attempt(capture))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_attempt(capture, attempt)


if __name__ == "__main__":
    unittest.main()
