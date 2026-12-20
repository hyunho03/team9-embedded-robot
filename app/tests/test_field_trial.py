import json
import os
import hashlib
from pathlib import Path
import shlex
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from field_trial import completed_motion, coordinator_command, evaluation_outcome, run_trial


class TrialCommandTest(unittest.TestCase):
    def command(self, stage, speed, evaluation=False):
        return coordinator_command(["bash", "jetson.sh"], [], Path("config"), Path("motion"),
                                   stage, speed, evaluation)

    def test_prepare_records_with_no_policy_motion(self):
        args = self.command("prepare", "half")
        self.assertEqual(args[2], "prepare")
        self.assertNotIn("--half-speed", args)
        self.assertNotIn("--until", args)
        self.assertIn("--log-dir", args)

    def test_normal_and_half_full_use_the_same_base_command(self):
        normal = self.command("full", "normal")
        self.assertEqual(self.command("full", "half"), [*normal, "--half-speed", "--duration", "120"])
        self.assertEqual(self.command("full", "normal", evaluation=True), [*normal, "--evaluation"])

    def test_evaluation_requires_complete_post_motion_recording(self):
        terminal = dict(event="finished", reason="terminal_target_reached", trial_elapsed_s=30,
                        post_motion_recording_complete=False)
        report = dict(evaluation=True, stage="full", drive_exit=0, recorder_exit=0, coordinator_result=terminal)
        self.assertFalse(completed_motion(report))
        terminal["post_motion_recording_complete"] = True
        self.assertTrue(completed_motion(report))
        terminal["trial_elapsed_s"] = 30.00001
        self.assertFalse(completed_motion(report))

    def test_evaluation_requires_physical_confirmation(self):
        for observation, expected in (("success", "passed"), ("failure", "failed"), ("unscored", "unscored")):
            report = dict(status="completed", observation={"outcome": observation})
            self.assertEqual(evaluation_outcome(report), expected)
        report.update(status="failed", observation={"outcome": "success"})
        self.assertEqual(evaluation_outcome(report), "failed")

    def test_trial_preserves_prepare_failure_and_config_hashes(self):
        fake_fcntl = SimpleNamespace(flock=lambda *_args: None, LOCK_EX=2, LOCK_NB=4)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config").mkdir()
            (root / "config" / "driver.joints.yaml").write_bytes(b"example")

            def failed_prepare(_root, directory, report, **_kwargs):
                (directory / "motion").mkdir()
                (directory / "motion" / "prepare.jsonl").write_text('{"event":"aborted"}\n', encoding="utf-8")
                report.update(coordinator_started=True, drive_exit=1, recorder_exit=0,
                              coordinator_result={"event": "aborted", "reason": "outside start posture"})

            with patch.dict(sys.modules, {"fcntl": fake_fcntl}), patch("field_trial.sys.stdin") as stdin, \
                    patch("field_trial.signal.SIGHUP", 1, create=True), patch("field_trial.signal.signal"), \
                    patch("field_trial.execute", side_effect=failed_prepare), patch("builtins.input", side_effect=["", ""]):
                stdin.isatty.return_value = True
                code = run_trial("prepare", root=root)
            self.assertEqual(code, 1)
            attempt, = (root / "logs").glob("trial_prepare_*/attempt.json")
            report = json.loads(attempt.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "failed")
            self.assertIsNone(report["hardware_time_scale"])
            self.assertEqual(report["configuration"]["driver_config"]["sha256"], hashlib.sha256(b"example").hexdigest())
            self.assertEqual(report["coordinator_result"]["reason"], "outside start posture")
            self.assertTrue((attempt.parent / "motion" / "prepare.jsonl").is_file())


SIMULATED_LAUNCHER = """
import json
import os
from pathlib import Path
import signal
import sys
import time

command, *args = sys.argv[1:]
def argument(flag):
    return args[args.index(flag) + 1]

if command == 'record':
    output = Path(argument('--output'))
    if (output.parent.parent / 'recorder_broken').exists():
        print('missing ROS feedback')
        sys.exit(1)
    def stop(_signum, _frame):
        (output / 'field_test.zip').write_bytes(b'fixture')
        sys.exit(0)
    signal.signal(signal.SIGINT, stop)
    Path(argument('--ready-file')).touch()
    while True:
        time.sleep(.1)

if command == 'driver-python':
    assert args[0] == 'direct_run.py'
    directory = Path(argument('--log-dir'))
    execute = '--execute' in args
    assert execute == directory.parent.name.startswith('trial_direct-hover_')
    assert os.environ['VISION_PYTHON'].endswith('/.runtime/vision/bin/python')
    row = {'event': 'finished', 'reason': 'direct_hover_reached' if execute else 'direct_dry_run'}
    (directory / 'motion.jsonl').write_text(json.dumps(row) + '\\n')
    sys.exit(0)
assert command == 'drive' and '--half-speed' in args
stage = argument('--until')
if stage == 'full':
    assert argument('--duration') == '120'
directory = Path(argument('--log-dir'))
app = directory.parent.parent.parent
if (app / 'motion_interrupt').exists():
    def interrupt(_signum, _frame):
        row = {'event': 'aborted', 'reason': 'interrupted'}
        (directory / 'motion.jsonl').write_text(json.dumps(row) + '\\n')
        sys.exit(1)
    signal.signal(signal.SIGTERM, interrupt)
    os.kill(os.getppid(), signal.SIGINT)
    while True:
        time.sleep(.1)
elif (app / 'motion_blocked').exists():
    print('preparation route missing', file=sys.stderr)
    row = {'event': 'aborted', 'reason': 'no route'}
    result = 1
elif stage == 'full':
    row = {'event': 'finished', 'reason': 'terminal_target_reached'}
    result = 0
else:
    row = {'event': 'finished', 'reason': 'before_closing'}
    result = 0
(directory / 'motion.jsonl').write_text(json.dumps(row) + '\\n')
sys.exit(result)
"""


@unittest.skipUnless(os.name == "posix", "Jetson launches local Bash processes")
class FieldTrialTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "config").mkdir()
        (self.root / "config" / "robot.v1.json").write_text(json.dumps({"commissioning": {"rig_id": "lab"}}))
        (self.root / "fake.py").write_text(SIMULATED_LAUNCHER)
        (self.root / "jetson.sh").write_text(f'exec {shlex.quote(sys.executable)} -B "$PWD/fake.py" "$@"\n')

    def run_with_observation(self, stage, answers):
        with patch("field_trial.sys.stdin") as stdin, patch("builtins.input", side_effect=answers):
            stdin.isatty.return_value = True
            code = run_trial(stage, root=self.root)
        reports = list((self.root / "logs").glob(f"trial_{stage}_*/attempt.json"))
        self.assertEqual(len(reports), 1)
        return code, json.loads(reports[0].read_text(encoding="utf-8")), reports[0].parent

    def test_direct_launch_preserves_half_speed_without_policy_clock(self):
        (self.root / "app").mkdir()
        (self.root / "app/direct_profile.json").write_text("{}")
        for stage, answers in (("direct-check", []), ("direct-hover", ["s", ""])):
            with self.subTest(stage=stage):
                code, report, directory = self.run_with_observation(stage, answers)
                self.assertEqual(code, 0, report.get("error"))
                self.assertEqual(report["speed"], "half")
                self.assertIsNone(report["hardware_time_scale"])
                self.assertEqual(report["direct_speed_fraction"], .5)
                self.assertEqual(report["status"], "completed")
                self.assertTrue((directory / "field_test.zip").is_file())

    def test_finished_motion_can_have_failed_grasp(self):
        code, report, directory = self.run_with_observation("full", ["f", "grip", "5 -3", "camera.mp4"])
        self.assertEqual(code, 0)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["observation"], {"outcome": "failure", "failure_stage": "grip",
                                                 "miss_base_mm": {"dx": 5.0, "dy": -3.0}, "note": "camera.mp4"})
        self.assertTrue((directory / "field_test.zip").is_file())
        self.assertEqual(report["field_archive_sha256"], {"field_test.zip": hashlib.sha256(b"fixture").hexdigest()})
        self.assertTrue((directory / "motion" / "motion.jsonl").is_file())

    def test_coordinator_rejection_persists_diagnostics_and_ros_archive(self):
        (self.root / "motion_blocked").touch()
        code, report, directory = self.run_with_observation("approach", ["", ""])
        self.assertEqual(code, 1)
        self.assertEqual(report["coordinator_result"], {"event": "aborted", "reason": "no route"})
        self.assertEqual(report["observation"]["outcome"], "unscored")
        self.assertIn("preparation route missing", (directory / "drive.log").read_text())
        self.assertEqual(report["field_archives"], ["field_test.zip"])

    def test_recorder_failure_blocks_motion_and_persists_reason(self):
        (self.root / "recorder_broken").touch()
        code, report, directory = self.run_with_observation("approach", [])
        self.assertEqual(code, 1)
        self.assertFalse(report["coordinator_started"])
        self.assertIsNone(report["drive_exit"])
        self.assertIn("missing ROS feedback", (directory / "recorder.log").read_text())
        self.assertIn("Recorder stopped", report["error"])

    def test_interrupt_stops_coordinator_and_keeps_both_logs(self):
        (self.root / "motion_interrupt").touch()
        code, report, directory = self.run_with_observation("approach", [""] + [EOFError()])
        self.assertEqual(code, 130)
        self.assertEqual(report["status"], "interrupted")
        self.assertEqual(report["signal"], "SIGINT")
        self.assertEqual(report["coordinator_result"], {"event": "aborted", "reason": "interrupted"})
        self.assertTrue((directory / "field_test.zip").is_file())


if __name__ == "__main__":
    unittest.main()
