from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import record_field as field


def message(names, positions, stamp=10):
    return NS(name=names, position=positions, velocity=[], effort=[],
              header=NS(frame_id="", stamp=NS(sec=stamp, nanosec=0)))


class FieldTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((field.ROOT/"robot.example.json").read_text())

    def event(self, stream, msg, previous=None):
        return field.make_event(stream, msg, 10 * 10**9, 100, self.config, previous)

    def test_driver_and_mapped_angles_in_named_order(self):
        self.config["joints"]["shoulder_pan"].update(sign=-1, offset_rad=.25)
        msg = message(list(reversed(field.JOINTS)), list(reversed(range(1, 7))))
        row = self.event("feedback", msg)
        self.assertTrue(row["valid"])
        self.assertEqual(row["driver_rad"], [1,2,3,4,5,6])
        self.assertEqual(row["model_rad"], [-.75,2,3,4,5,6])
        self.assertEqual(row["raw_names"], msg.name)
        self.assertEqual(row["receipt_monotonic_ns"], 100)

    def test_partial_target_and_invalid_feedback_are_preserved(self):
        self.assertTrue(self.event("target", message(["gripper"], [.4]))["partial_target"])
        row = self.event("feedback", message(["gripper"], [float("nan")], 9), 9 * 10**9)
        self.assertFalse(row["valid"])
        self.assertIsNone(row["model_rad"])
        self.assertEqual(row["raw_position_rad"], [None])
        self.assertIn("stale_source_timestamp", row["issues"])
        self.assertIn("nonincreasing_source_timestamp", row["issues"])
        json.dumps(row, allow_nan=False)

    def test_archive_selects_only_current_run_and_keeps_static_observation(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp)/"runs"
            runs.mkdir()
            (runs/"earlier.jsonl").write_text('{}\n')
            args = field.parse_args(["--output",tmp,"--trial-log-dir",str(runs),"--static","--tip-gap-mm","0",
                                     "--ask-outcome"])
            def listen(args, config, save):
                row = self.event("feedback", message(field.JOINTS,[0]*6))
                save(row)
                p = runs/"new.jsonl"
                p.write_text(json.dumps(dict(event="policy_start", monotonic_s=time.monotonic()))+"\n")
                coarse_ns = time.time_ns()-10**9
                os.utime(p, ns=(coarse_ns, coarse_ns))
                (runs/"copied_old.jsonl").write_text('{"event":"policy_start","monotonic_s":0}\n')
                return "completed"
            with patch.object(field, "subscribe", side_effect=listen), patch("builtins.input", return_value="f"), redirect_stdout(io.StringIO()):
                self.assertEqual(field.record(args), 0)
            archive, = Path(tmp).glob("field_*.zip")
            with ZipFile(archive) as z:
                names = z.namelist()
                self.assertIn(archive.stem+"/trial_logs/new.jsonl",names)
                self.assertFalse(any("earlier" in name or "copied_old" in name for name in names))
                meta = json.loads(z.read(archive.stem+"/metadata.json"))
                self.assertEqual(meta["annotations"]["tip_gap_mm"],0)
                self.assertEqual(meta["annotations"]["outcome"],"failure")
                self.assertEqual(meta["annotations"]["outcome_source"],"post_capture_observer")
                self.assertTrue(meta["static_reference"])
                self.assertEqual(meta["session_id"],archive.stem)
                summary = json.loads(z.read(archive.stem+"/summary.json"))
                self.assertEqual(summary["valid"], {"feedback":1,"target":0})
                self.assertFalse(summary["motor_output"])

    def test_no_feedback_fails_but_produces_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(field,"subscribe",return_value="completed"), redirect_stdout(io.StringIO()):
                self.assertEqual(field.record(field.parse_args(["--output",tmp])),1)
            archive, = Path(tmp).glob("field_*.zip")
            with ZipFile(archive) as z:
                self.assertEqual(json.loads(z.read(archive.stem+"/summary.json"))["status"],"no_valid_feedback")

    def test_labels_require_static(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            field.parse_args(["--tip-gap-mm","0"])


if __name__ == "__main__":
    unittest.main()
