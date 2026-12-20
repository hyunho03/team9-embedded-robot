from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_field import read_trials, trial_summary
from record_field import parse_args, record


class TrialSummaryTest(unittest.TestCase):
    def test_includes_preparation_in_wall_time_and_keeps_legacy_abort(self):
        rows = [
            dict(event="policy_ready", monotonic_s=90.0),
            dict(event="trial_start", monotonic_s=100.0),
            dict(event="prepare_start", monotonic_s=100.1),
            dict(event="prepare_finished", monotonic_s=103.5),
            dict(event="camera_snapshot", monotonic_s=104.0, x_m=.3, y_m=.01, yaw_rad=.1),
            dict(event="episode_start", monotonic_s=104.1),
            dict(event="tick", monotonic_s=105.0, policy={"segment": 0}),
            dict(event="sent", monotonic_s=105.1),
            dict(event="tick", monotonic_s=108.0, policy={"segment": 2}),
            dict(event="aborted", reason="tracking failure"),
        ]
        result = trial_summary([json.dumps(row) for row in rows])
        self.assertEqual(result["time_origin"], "trial_start")
        self.assertEqual(result["initial_camera_snapshot"]["x_m"], .3)
        self.assertIn({"event": "policy_segment", "segment": 2, "elapsed_s": 8.0}, result["timeline"])
        terminal = result["timeline"][-1]
        self.assertEqual(terminal["reason"], "tracking failure")
        self.assertIsNone(terminal["elapsed_s"])

    def test_reads_associated_coordinator_jsonl_from_field_zip(self):
        with TemporaryDirectory() as folder:
            capture = Path(folder) / "capture.zip"
            with ZipFile(capture, "w") as archive:
                archive.writestr("field_1/metadata.json", "{}")
                archive.writestr("field_1/trial_logs/run.jsonl", '{"event":"episode_start","monotonic_s":10}')
            result = read_trials(capture, {"trial_logs": [{"path": "trial_logs/run.jsonl"}]}, None)
            self.assertEqual(result["run.jsonl"]["time_origin"], "episode_start")

    def test_preserves_operator_video_and_observed_failure_time(self):
        args = parse_args(["--outcome", "failure", "--video-ref", "side.mp4",
                           "--failure-stage", "missed grasp", "--failure-at-s", "8.5"])
        self.assertEqual(args.video_ref, "side.mp4")
        self.assertEqual(args.failure_stage, "missed grasp")
        self.assertEqual(args.failure_at_s, 8.5)

    def test_dedicated_recording_preserves_complete_run_and_rejects_ambiguous_logs(self):
        for mode in ("complete", "aborted", "ambiguous", "incomplete", "missing"):
            with self.subTest(mode=mode), TemporaryDirectory() as folder:
                root = Path(folder)
                runs = root / "runs"
                runs.mkdir()
                marker = runs / "recorder.ready"
                args = parse_args(["--output", str(root), "--trial-log-dir", str(runs),
                                   "--single-trial", "--ready-file", str(marker)])

                def listen(args, config, save):
                    self.assertFalse(marker.exists())
                    save(dict(stream="feedback", valid=True, issues=[]))
                    self.assertTrue(marker.read_text().strip().startswith("field_"))
                    if mode != "missing":
                        rows = [{"event": "attempt_start", "monotonic_s": time.monotonic()}]
                        if mode != "incomplete":
                            terminal = "aborted" if mode == "aborted" else "finished"
                            rows.append({"event": terminal, "monotonic_s": time.monotonic()})
                        (runs / "attempt.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
                    if mode == "ambiguous":
                        (runs / "second.jsonl").write_text("{}\n")
                    return "interrupted"

                with patch("record_field.subscribe", side_effect=listen), redirect_stdout(io.StringIO()):
                    self.assertEqual(record(args), 0 if mode in ("complete", "aborted") else 1)
                archive, = root.glob("field_*.zip")
                with ZipFile(archive) as bundle:
                    summary = json.loads(bundle.read(f"{archive.stem}/summary.json"))
                    self.assertEqual(summary["trial_log_status"], "complete" if mode == "aborted" else mode)
                    if mode == "aborted":
                        self.assertEqual(summary["trial_logs"][0]["terminal_event"], "aborted")
                    if mode in ("missing", "ambiguous"):
                        self.assertEqual(summary["trial_logs"], [])

    def test_initial_image_is_kept_separately_from_report_snapshot(self):
        rows = ['{"event":"camera_snapshot","x_m":0.32,"image_jpeg_b64":"test-image"}']
        images = []
        result = trial_summary(rows, images)
        self.assertEqual(images, ["test-image"])
        self.assertNotIn("image_jpeg_b64", result["initial_camera_snapshot"])


if __name__ == "__main__":
    unittest.main()
