"""Use one live vision stream across a series of fixed-cube trials."""

import math
import time

from run_jetson import JsonProcess


class SessionVision:
    def __init__(self, interpreter, camera, *, evidence=False):
        self.evidence = evidence
        self._interpreter = interpreter
        self._camera = camera
        self._process = None
        self._started = False
        self._last_request_at = -math.inf

    def start(self, timeout=60.):
        if self._started:
            raise RuntimeError("Vision session already started")
        self._started = True
        self._process = JsonProcess(self._interpreter, "vision/live_pose.py",
                                    "--calibration", self._camera, "--device", "0",
                                    "--include-frame", *(["--evidence-frames"] if self.evidence else []))
        try:
            row = self._process.receive(timeout)
            self.check()
            # The first inference can demonstrate readiness with an empty board.
            self._validate_source(row)
            return dict(pid=self._process.proc.pid, calibration_status=row["calibration_status"],
                        inference_device=row["inference_device"], stamp_monotonic_s=row["stamp_monotonic_s"])
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _validate_source(row):
        if row.get("calibration_status") != "registered":
            raise ValueError("Motion requires a registered camera-to-base calibration")
        if row.get("inference_device") != "cuda:0":
            raise ValueError("Direct approach requires cube detection on cuda:0")

    def check(self):
        if self._process is None or self._process.proc.poll() is not None:
            raise RuntimeError("Vision session is not running")

    def snapshot(self, trial_id, requested_at, timeout, record):
        self.check()
        now = time.monotonic()
        if (not math.isfinite(requested_at) or requested_at > now
                or requested_at <= self._last_request_at):
            raise ValueError("Vision request needs a new monotonic trial start")
        self._last_request_at = requested_at
        deadline = now + timeout
        last_reason = None
        while (remaining := deadline - time.monotonic()) > 0:
            row = self._process.receive(remaining)
            self.check()
            self._validate_source(row)
            if row.get("valid"):
                now = time.monotonic()
                stamp = row["stamp_monotonic_s"]
                first_stamp = row["window_start_monotonic_s"]
                if now >= deadline:
                    break
                # The child continuously slides its original 15-frame window.
                # Accept only a window wholly captured after this trial request.
                if requested_at <= first_stamp <= stamp <= now and now-stamp <= .5:
                    if not isinstance(row.get("image_jpeg_b64"), str) or not row["image_jpeg_b64"]:
                        raise ValueError("Stable cube pose is missing its frame evidence")
                    return dict(row, trial_id=trial_id)
                reason = "waiting_for_fresh_stable_window"
            else:
                reason = row.get("reason", "invalid_frame")
            if reason != last_reason:
                record("camera_wait", trial_id=trial_id, reason=reason)
                last_reason = reason
        raise TimeoutError(f"No fresh stable cube pose in trial {trial_id}. Last measurement: {last_reason}")

    def after_hold(self, trial_id, earliest, timeout):
        """Skip queued frames. A pad hiding the cube must not suppress evidence."""
        deadline = time.monotonic()+timeout
        while (remaining := deadline-time.monotonic()) > 0:
            row = self._process.receive(remaining)
            self.check()
            self._validate_source(row)
            now = time.monotonic()
            stamp = row["stamp_monotonic_s"]
            if (earliest <= row["read_started_monotonic_s"] <= stamp <= now < deadline
                    and now-stamp <= .25 and row.get("image_jpeg_b64")):
                return dict(row, trial_id=trial_id)
        raise TimeoutError("Missing fresh post-hold frame")

    def close(self):
        if self._process is not None:
            process, self._process = self._process, None
            process.close()
