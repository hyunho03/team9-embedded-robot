"""Verify field recorder lifecycle without starting ROS or a subprocess."""

from hashlib import sha256
import json
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import session_recorder as recorder


class Clock:
    def __init__(self):
        self.now = 0.

    def monotonic(self):
        return self.now

    def sleep(self, delta):
        self.now += delta


class SessionRecorderTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        config = self.root / "config"
        config.mkdir()
        (config / "robot.v1.json").write_text(json.dumps({"commissioning": {"rig_id": "arm"}}), encoding="utf-8")
        self.clock = Clock()
        patcher = patch.object(recorder, "time", self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)

    def new_trial(self, name="A"):
        directory = self.root / name
        (directory / "motion").mkdir(parents=True)
        return recorder.SessionRecorder(self.root, directory)

    def test_three_rounds_use_isolated_recordings(self):
        for index, pose in enumerate(("A", "B", "A"), 1):
            owner = self.new_trial(f"{index}_{pose}")
            process = Mock(returncode=0)
            process.poll.return_value = None

            def launch(*args, **kwargs):
                owner.ready.write_text("field_test\n", encoding="utf-8")
                return process

            with patch.object(recorder.subprocess, "Popen", side_effect=launch) as popen:
                self.assertEqual(owner.start()["recorder_session_id"], "field_test")
            args = popen.call_args.args[0]
            self.assertEqual(args[:3], ["bash", str(self.root / "jetson.sh"), "record"])
            self.assertEqual(args[args.index("--trial-log-dir") + 1], str(owner.motion))
            self.assertEqual(args[args.index("--output") + 1], str(owner.directory))
            self.assertIn("--single-trial", args)
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
            owner.check(min_remaining=30.)
            archive = owner.directory / "field_test.zip"
            archive.write_bytes(pose.encode())
            expected = dict(recorder_exit=0, field_archives=["field_test.zip"],
                            field_archive_sha256={"field_test.zip": sha256(pose.encode()).hexdigest()})
            self.assertEqual(owner.close(), expected)
            self.assertEqual(owner.close(), expected)
            process.send_signal.assert_called_once_with(signal.SIGINT)

    def test_ready_timeout_reaps_child(self):
        owner = self.new_trial()
        process = Mock(returncode=1)
        process.poll.return_value = None
        with patch.object(recorder.subprocess, "Popen", return_value=process), self.assertRaises(TimeoutError):
            owner.start(timeout=.11)
        self.assertAlmostEqual(self.clock.now, .11)
        self.assertEqual(owner.close()["recorder_exit"], 1)
        process.send_signal.assert_called_once_with(signal.SIGINT)

    def test_expired_or_stopped_recording_rejects_trial(self):
        owner = self.new_trial()
        process = Mock()

        def launch(*args, **kwargs):
            owner.ready.write_text("field_test\n", encoding="utf-8")
            process.poll.return_value = None
            return process

        with patch.object(recorder.subprocess, "Popen", side_effect=launch):
            owner.start()
        self.clock.now = recorder.RECORDING_SECONDS - 15.
        with self.assertRaisesRegex(TimeoutError, "recorder time limit"):
            owner.check(min_remaining=30.)
        process.poll.return_value = 0
        process.returncode = 0
        with self.assertRaisesRegex(RuntimeError, "recorder stopped"):
            owner.check()
        self.assertEqual(owner.close()["recorder_exit"], 0)
        process.send_signal.assert_not_called()

    def test_rejects_preexisting_motion_log_before_launch(self):
        owner = self.new_trial()
        (owner.motion / "prior.jsonl").touch()
        with patch.object(recorder.subprocess, "Popen") as popen, self.assertRaises(ValueError):
            owner.start()
        popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
