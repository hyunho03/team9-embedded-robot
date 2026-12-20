"""Own one fix5 trial recorder using the existing field recording command."""

import json
import math
from pathlib import Path
import signal
import subprocess
import time

from field_trial import archive_sha256, stop_process


RECORDING_SECONDS = 300.


class SessionRecorder:
    def __init__(self, root, directory):
        self.root = Path(root).resolve()
        self.directory = Path(directory).resolve()
        self.motion = self.directory / "motion"
        self.ready = self.directory / ".recorder-ready"
        self.process = None
        self.deadline = None
        self._closed = False
        self._result = None

    def start(self, timeout=20.):
        """Return after the child receives its first valid ROS joint feedback."""
        if self.process is not None or self._closed:
            raise RuntimeError("A recorder can only be started once per trial")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Recorder startup timeout must be positive and finite")
        if (not self.motion.is_dir() or any(self.motion.glob("*.jsonl")) or self.ready.exists()
                or any(self.directory.glob("field_*.zip"))):
            raise ValueError("Use a new trial directory with an empty motion log")
        config = self.root / "config"
        robot = config / "robot.v1.json"
        rig_id = json.loads(robot.read_text(encoding="utf-8"))["commissioning"]["rig_id"]
        args = [
            "bash", str(self.root / "jetson.sh"), "record", "--robot-config", str(robot),
            "--calibration", str(config / "camera.json"), "--rig-id", rig_id,
            "--duration", str(RECORDING_SECONDS), "--output", str(self.directory),
            "--trial-log-dir", str(self.motion), "--single-trial", "--ready-file", str(self.ready),
        ]
        started = time.monotonic()
        self.deadline = started + RECORDING_SECONDS
        with (self.directory / "recorder.log").open("xb") as transcript:
            self.process = subprocess.Popen(args, cwd=self.root, stdin=subprocess.DEVNULL,
                                            stdout=transcript, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = started + timeout
            while time.monotonic() < deadline:
                self.check()
                if self.ready.is_file():
                    # An empty marker can be observed between open("x") and write().
                    session_id = self.ready.read_text(encoding="utf-8").strip()
                    if session_id:
                        self.check()
                        return dict(recorder_session_id=session_id, recorder_ready_monotonic_s=time.monotonic(),
                                    recorder_deadline_monotonic_s=self.deadline)
                time.sleep(min(.05, max(0., deadline - time.monotonic())))
            raise TimeoutError("No fresh ROS feedback reached the recorder. See recorder.log")
        except (Exception, KeyboardInterrupt):
            self.close()
            raise

    def check(self, *, min_remaining=0.):
        if self.process is None or self._closed:
            raise RuntimeError("Trial recorder is not running")
        if self.process.poll() is not None:
            raise RuntimeError("Trial recorder stopped. See recorder.log")
        if time.monotonic() + min_remaining >= self.deadline:
            raise TimeoutError("Trial recorder time limit reached. Start a new trial")

    def close(self):
        """Stop after the terminal motion row has flushed so it joins the archive."""
        if self._result is None:
            self._closed = True
            status = stop_process(self.process, signal.SIGINT) if self.process is not None else None
            archives = sorted(self.directory.glob("field_*.zip"))
            self._result = dict(recorder_exit=status, field_archives=[path.name for path in archives],
                                field_archive_sha256={path.name: archive_sha256(path) for path in archives})
        return self._result.copy()
