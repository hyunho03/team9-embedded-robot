from contextlib import ExitStack
import csv
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_field import analyze, capture_report, compare_reports, trial_summary
import test_analyze_field as fixtures


Geometry = fixtures.Geometry
row = fixtures.row


class FieldAttemptAnalysis(unittest.TestCase):
    def test_feedback_velocity_excludes_gaps_and_invalid_rows(self):
        fixture = fixtures.FieldAnalysis()
        fixture.setUp()
        logs = [
            {"event": "trial_start", "monotonic_s": 3.0},
            {"event": "prepare_start", "monotonic_s": 3.01},
            {"event": "episode_start", "monotonic_s": 3.2},
            {"event": "tick", "monotonic_s": 3.23, "policy": {"segment": 0}, "policy_response_s": .011},
            {"event": "sent", "monotonic_s": 3.24, "segment": 0},
        ]
        trial = trial_summary(map(json.dumps, logs))
        events = [
            row("feedback", 0.02), row("feedback", 0.04, .01),
            row("target", 0.25, .05), row("feedback", .26, .02), row("feedback", .28, .03),
            row("feedback", .30, valid=False), row("feedback", .32, .05),
            row("feedback", .9, .6),
        ]
        output = io.StringIO()
        result = analyze(fixture.metadata, events, Geometry(), csv.writer(output), trial=trial)
        data = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(trial["policy_response_s"]["samples"], 1)
        self.assertEqual(data[1]["phase"], "preparation")
        self.assertEqual(data[3]["phase"], "approach")
        self.assertEqual(data[5]["shoulder_pan_velocity_rad_s"], "")
        self.assertAlmostEqual(result["tracking"]["largest_feedback_gap_s"], .58)
        self.assertEqual(result["tracking"]["phases"]["approach"]["velocity_samples"], 2)
        self.assertAlmostEqual(result["tracking"]["phases"]["approach"]["peak_abs_error_rad"][0], .03)

    def test_attempt_with_no_zip_and_truncated_coordinator_log(self):
        with TemporaryDirectory() as dirname, ExitStack() as stack:
            folder = Path(dirname)
            (folder / "attempt.json").write_text(json.dumps({
                "stage": "approach", "status": "failed", "speed": "half", "observation": {
                    "outcome": "failure", "failure_stage": "close", "note": "missed cube",
                },
            }))
            (folder / "motion").mkdir()
            (folder / "motion" / "test.jsonl").write_text(
                '{"event":"driver_feasibility","report":{"feasible":false}}\n'
                '{"event":"aborted","reason":"test"}\n{"event":'
            )
            output = io.StringIO()
            report = capture_report(folder, stack, samples=csv.writer(output))
            self.assertEqual(report["capture_status"], "recording_missing")
            self.assertEqual(report["coordinator_trials"]["test.jsonl"]["unreadable_log_lines"], 1)
            self.assertEqual(report["operator_annotations"]["note"], "missed cube")
            self.assertIn("driver_screen_blocked", report["diagnostic_flags"])
            self.assertIn("shoulder_pan_velocity_rad_s", output.getvalue())

    def test_comparison_suppresses_delta_for_changed_pose(self):
        fixture = fixtures.FieldAnalysis()
        fixture.setUp()
        a = analyze(fixture.metadata, [row("target", .1, .1), row("feedback", .11)], Geometry())
        a.update({"capture": {"rig_id": "lab", "camera_calibration_sha256": "same"},
                  "field_attempt": {"stage": "approach", "hardware_time_scale": 2, "evaluation": False},
                  "coordinator_trials": {"run": {"initial_camera_snapshot": {"x_m": .3, "y_m": 0., "yaw_rad": 0.},
                                                   "initial_joints_rad": [0.] * 6}}})
        b = json.loads(json.dumps(a))
        self.assertTrue(compare_reports(a, b)["comparable_for_tracking_delta"])
        b["coordinator_trials"]["run"]["initial_camera_snapshot"]["x_m"] += .01
        self.assertIsNone(compare_reports(a, b)["rmse_delta_rad"])
