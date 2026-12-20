"""Run one locally observed cube trial. Hardware output is opt-in."""

import argparse
from contextlib import ExitStack
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time

from motion_stage import MAX_DIAGNOSTIC_POLICY_S, STAGES, stage_stop_reason


ROOT = Path(__file__).resolve().parent
PERIOD = 0.05
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


class TrialJournal:
    """Flush each event and retain the last available measurements for an abort."""

    def __init__(self, stream):
        self.stream = stream
        self.last_event = None
        self.last_joints = None
        self.last_target = None
        self.cube_pose = None
        self.hold_complete = None

    def __call__(self, event, **values):
        self.stream.write(json.dumps(dict(event=event, monotonic_s=time.monotonic(), **values),
                                     allow_nan=False) + "\n")
        self.stream.flush()
        self.last_event = event
        if "joints_rad" in values:
            self.last_joints = values["joints_rad"]
        if event in ("prepare_command", "sent"):
            self.last_target = values["command_rad"]
        if event == "camera_snapshot":
            self.cube_pose = [values[key] for key in ("x_m", "y_m", "yaw_rad")]
        if event == "post_motion_hold":
            self.hold_complete = values["post_motion_recording_complete"]

    def aborted(self, error, args):
        start = getattr(args, "trial_start", None)
        self("aborted", reason=str(error) or type(error).__name__, error_type=type(error).__name__,
             last_event=self.last_event, last_measured_joints_rad=self.last_joints,
             last_published_command_rad=self.last_target, initial_cube_pose=self.cube_pose,
             trial_elapsed_s=None if start is None else time.monotonic() - start,
             physical_success="unscored", post_motion_recording_complete=self.hold_complete)


class JsonProcess:
    """Bounded wait for a flushed JSON line, with child diagnostics on stderr."""

    def __init__(self, interpreter, script, *args):
        environment = os.environ.copy()
        self.script = script
        if script == "policy_runner.py":
            environment["MUJOCO_GL"] = "disable"
        command = [interpreter, "-B", "-u", str(ROOT / script), *map(str, args)]
        options = dict(stdin=subprocess.PIPE, text=True, bufsize=1, env=environment)
        if os.name == "posix":
            # Jetson camera libraries can write directly to fd 1, even during import.
            read_fd, write_fd = os.pipe()
            self.replies = os.fdopen(read_fd, encoding="utf-8")
            try:
                environment["JETSON_JSON_REPLY_FD"] = str(write_fd)
                self.proc = subprocess.Popen(command, stdout=sys.stderr, pass_fds=(write_fd,), **options)
            except BaseException:
                self.replies.close()
                raise
            finally:
                os.close(write_fd)
        else:
            self.proc = subprocess.Popen(command, stdout=subprocess.PIPE, **options)
            self.replies = self.proc.stdout
        self.lines = queue.Queue(maxsize=2 if script == "vision/live_pose.py" else 0)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.replies:
                self._enqueue(line)
        finally:
            self._enqueue(None)

    def _enqueue(self, line):
        try:
            self.lines.put_nowait(line)
        except queue.Full:
            try:
                self.lines.get_nowait()
            except queue.Empty:
                pass  # The consumer already took the previous frame.
            self.lines.put_nowait(line)

    def receive(self, timeout):
        try:
            line = self.lines.get(timeout=max(0, timeout))
        except queue.Empty:
            raise TimeoutError(f"No response from {self.script}") from None
        if line is None:
            raise RuntimeError(f"Child exited: {self.script} (check stderr)")
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{self.script}: invalid JSON reply at column {exc.colno}: {line[:160]!r}") from exc
        if not isinstance(message, dict) or message.get("error"):
            raise ValueError(f"{self.script}: invalid response: {message}")
        return message

    def request(self, payload, timeout):
        self.proc.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
        self.proc.stdin.flush()
        return self.receive(timeout)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.reader.join(timeout=1)
        self.proc.stdin.close()
        self.replies.close()


def recorded_snapshot(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream), None)
    if row is None:
        raise ValueError("No recorded snapshot in CSV")
    yaw = math.radians(float(row["yaw_deg"]))
    if not all(math.isclose(float(row[key]), value, abs_tol=1e-5)
               for key, value in (("sin4yaw", math.sin(4*yaw)), ("cos4yaw", math.cos(4*yaw)))):
        raise ValueError("Recorded yaw and encoded angle disagree")
    return [float(row["X_m"]), float(row["Y_m"]), yaw], [float(row[key]) for key in JOINTS]


def live_pose(vision, args, min_stamp, record):
    deadline = min(time.monotonic() + args.camera_timeout, getattr(args, "trial_deadline", math.inf))
    last_reason = None
    while time.monotonic() < deadline:
        row = vision.receive(deadline - time.monotonic())
        if not row.get("valid"):
            if last_reason != row.get("reason"):
                print("camera:", row.get("reason"), file=sys.stderr)
                last_reason = row.get("reason")
                record("camera_wait", reason=last_reason)
            continue
        stamp = row["stamp_monotonic_s"]
        if row.get("window_start_monotonic_s", stamp) < min_stamp or not 0 <= time.monotonic() - stamp <= 0.5:
            last_reason = "waiting_for_fresh_stable_window"
            continue
        if args.mode == "drive" and row["calibration_status"] != "registered":
            raise ValueError("Motion requires a registered camera-to-base calibration")
        return row
    raise TimeoutError(f"No stable cube pose. Last measurement: {last_reason}")


def remaining(deadline, maximum):
    timeout = min(maximum, deadline - time.monotonic())
    if timeout <= 0:
        raise TimeoutError("Physical trial deadline reached")
    return timeout


def complete_post_motion_hold(trial_deadline, record):
    started = time.monotonic()
    hold_until = started + 2.0
    time.sleep(max(0, min(hold_until, trial_deadline) - time.monotonic()))
    ended = time.monotonic()
    complete = hold_until <= ended <= trial_deadline
    record("post_motion_hold", hold_acknowledged=True, post_motion_recording_complete=complete,
           hold_started_monotonic_s=started, hold_elapsed_s=ended - started)
    if not complete:
        raise TimeoutError("Physical trial deadline reached before the full two-second hold")
    return ended


def prepare_robot(robot, args, record):
    from preparation import load_route, minimum_nominal_move_s, move_to_ready, validate_start
    from vision.check_camera import validate_receipt

    driver_config = os.environ.get("JETSON_CUBE_DRIVER_CONFIG")
    validate_receipt(args.camera_receipt, args.calibration, source=args.source, sensor_id=args.sensor_id,
                     required_device="0" if driver_config else None)
    record("camera_field_check", receipt=str(args.camera_receipt),
           sha256=hashlib.sha256(args.camera_receipt.read_bytes()).hexdigest())
    start, waypoints, tolerance, speeds, duration, hz = load_route(
        args.preparation, args.robot_config, args.driver_speeds,
    )
    config = json.loads(args.robot_config.read_text(encoding="utf-8"))
    if config["calibrated"] is not True or not config.get("commissioning"):
        raise ValueError("Preparation requires the commissioned rig mapping")
    if config["commissioning"].get("camera_config_sha256") != hashlib.sha256(args.calibration.read_bytes()).hexdigest():
        raise ValueError("The field-checked camera differs from the commissioned camera")
    expected_driver_hash = config["commissioning"].get("driver_config_sha256")
    if driver_config:
        from driver_profile import validate_config_pair

        driver_path = Path(driver_config)
        if expected_driver_hash != hashlib.sha256(driver_path.read_bytes()).hexdigest():
            raise ValueError("Bundled driver configuration does not match the commissioned rig")
        validate_config_pair(driver_path, args.driver_speeds)
        record("driver_profile", profile=robot.verify_driver_profile(expected_driver_hash))
    captured = robot.read(timeout=2)
    record("prepare_feedback", joints_rad=captured)
    validate_start(captured, start, tolerance)
    for q in (captured, *waypoints):
        robot.validate_target(q)
    with tempfile.TemporaryDirectory(prefix="jetson-cube-route-") as folder:
        request = Path(folder) / "route.json"
        request.write_text(json.dumps({"start_rad": captured, "waypoints_rad": waypoints}),
                           encoding="utf-8")
        subprocess.run(
            [args.policy_python, "-B", str(ROOT / "preparation.py"),
             "--robot-config", str(args.robot_config), "--request", str(request)],
            check=True, timeout=30, env=dict(os.environ, MUJOCO_GL="disable"),
        )
    record("prepare_path_checked", joints_rad=captured, waypoints_rad=waypoints,
           minimum_nominal_move_s=minimum_nominal_move_s(captured, waypoints, speeds),
           preparation_sha256=hashlib.sha256(args.preparation.read_bytes()).hexdigest())
    if args.dry_run:
        record("finished", reason="preparation_dry_run", motor_output=False)
        return
    input("Clear the work area and press Enter for the trial start signal: ")
    args.trial_start = time.monotonic()
    args.trial_deadline = args.trial_start + 30 if args.evaluation else math.inf
    record("trial_start", start_monotonic_s=args.trial_start, evaluation=args.evaluation)
    actual = robot.arm(checked_start=captured, deadline=args.trial_deadline)
    record("torque_acknowledged", joints_rad=actual)
    move_to_ready(robot, actual, waypoints, speeds, hz,
                  min(time.monotonic() + duration, args.trial_deadline), record)


def run(args, record):
    retry_scanlines = getattr(args, "retry_scanlines", False)
    scale = 2 if getattr(args, "half_speed", False) else 1
    hardware_period = PERIOD * scale
    diagnostic = getattr(args, "diagnostic", False)
    if retry_scanlines and args.mode != "preview":
        raise ValueError("--retry-scanlines requires preview mode")

    with ExitStack() as cleanup:
        record("policy_start")
        policy_options = ["--preview"] if args.mode == "preview" else []
        if diagnostic:
            policy_options.append("--diagnostic")
        policy = JsonProcess(args.policy_python, "policy_runner.py", *policy_options)
        cleanup.callback(policy.close)
        ready = policy.receive(90)
        if ready.get("ready") is not True:
            raise RuntimeError(f"Unexpected policy greeting: {ready}")
        record("policy_ready", mode=args.mode, metadata=ready)
        robot = None
        if args.mode == "sample":
            pose, joints = recorded_snapshot(args.capture)
            record("recorded_input", path=str(args.capture))
        else:
            from robot_io import RobotIO

            record("feedback_start", config_path=str(args.robot_config))
            moving = args.mode in ("drive", "prepare") and not args.dry_run
            robot = RobotIO(config_path=args.robot_config, enable_motion=moving)
            cleanup.callback(robot.close)
            initial_feedback = robot.read(timeout=5)
            record("joint_feedback", joints_rad=initial_feedback)
            record("robot_configuration", sha256=hashlib.sha256(args.robot_config.read_bytes()).hexdigest(),
                   configuration=json.loads(args.robot_config.read_text(encoding="utf-8")))
            if args.mode == "prepare":
                prepare_robot(robot, args, record)
                if not args.dry_run:
                    if not robot.stop():
                        raise RuntimeError("Driver hold request could not be acknowledged")
                    record("finished", reason="ready_pose_reached", hold_acknowledged=True,
                           trial_elapsed_s=time.monotonic() - args.trial_start)
                return
            options = ["--calibration", args.calibration, "--include-frame"]
            if retry_scanlines:
                options.append("--retry-scanlines")
            for flag, value in (("--source", args.source), ("--sensor-id", args.sensor_id),
                                ("--device", args.device)):
                if value is not None:
                    options.extend([flag, value])
            record("camera_start", calibration_path=str(args.calibration))
            vision = JsonProcess(args.vision_python, "vision/live_pose.py", *options)
            cleanup.callback(vision.close)
            if args.mode == "drive":
                config = json.loads(args.robot_config.read_text(encoding="utf-8"))
                camera_sha = config.get("commissioning", {}).get("camera_config_sha256")
                measured_sha = hashlib.sha256(args.calibration.read_bytes()).hexdigest()
                record("camera_calibration", sha256=measured_sha, expected_sha256=camera_sha)
                if camera_sha != measured_sha:
                    raise ValueError("Camera calibration does not match commissioned robot configuration")
                warm_frame = vision.receive(args.camera_timeout)
                if warm_frame.get("calibration_status") != "registered":
                    raise ValueError("Motion requires a registered camera-to-base calibration")
                prepare_robot(robot, args, record)
                cleanup.callback(robot.stop)
            camera = live_pose(vision, args, time.monotonic(), record)
            # Save the policy's exact pose and matching frame even if preflight rejects the trial.
            record("camera_snapshot", **camera)
            if args.mode == "drive":
                snapshot = [camera["x_m"], camera["y_m"], camera["yaw_rad"]]
                initial = robot.read(timeout=1)
                record("joint_feedback", joints_rad=initial)
                record("driver_feasibility_start", pose=snapshot, joints_rad=initial)
                feasibility = subprocess.run(
                    [args.policy_python, "-B", str(ROOT/"check_driver.py"),
                     "--driver-speeds", str(args.driver_speeds), "--robot-config", str(args.robot_config),
                     "--pose", *map(str, snapshot), "--initial-joints", *map(str, initial),
                     "--until", args.until, "--duration", str(args.duration), "--planned-end",
                     *(["--half-speed"] if scale == 2 else []),
                     *(["--diagnostic"] if diagnostic else [])],
                    capture_output=True, text=True, timeout=remaining(args.trial_deadline, 90 if diagnostic else 30),
                    env=dict(os.environ, MUJOCO_GL="disable"),
                )
                if feasibility.returncode not in (0, 1) or not feasibility.stdout.strip():
                    raise RuntimeError(f"Driver feasibility check failed: {feasibility.stderr.strip()}")
                check = json.loads(feasibility.stdout)
                record("driver_feasibility", report=check, pose=snapshot, joints_rad=initial)
                if feasibility.returncode or not check["feasible"] or not check["coverage_complete"]:
                    raise RuntimeError(f"Policy motion blocked by feasibility check: {check['first_issue']}")
                # Validate that the observed setup still matches the screened trial.
                latest = live_pose(vision, args, time.monotonic(), record)
                latest.pop("image_jpeg_b64", None)
                yaw_delta = (latest["yaw_rad"] - camera["yaw_rad"] + math.pi/4) % (math.pi/2) - math.pi/4
                record("camera_recheck", **latest)
                if (math.hypot(latest["x_m"] - camera["x_m"], latest["y_m"] - camera["y_m"]) > 0.0025
                    or abs(yaw_delta) > math.radians(3)):
                    raise ValueError("Cube moved during preflight. Start a new trial.")
                stamp = latest["stamp_monotonic_s"]
            else:
                stamp = camera["stamp_monotonic_s"]
            vision.proc.terminate()
            pose = [camera["x_m"], camera["y_m"], camera["yaw_rad"]]
            joints = robot.read(timeout=1)
            record("joint_feedback", joints_rad=joints)
            if args.mode == "drive" and any(abs(a-b) > 0.01 for a, b in zip(initial, joints)):
                raise ValueError("Arm moved during preflight. Start a new trial.")
            if not 0 <= time.monotonic() - stamp <= 0.5:
                raise TimeoutError("Cube snapshot expired before episode start; check camera/joint latency")
            if args.mode == "drive" and args.evaluation:
                record("policy_time_budget", remaining_s=remaining(args.trial_deadline, 30),
                       screened_motion_s=check["screened_policy_horizon_s"] * scale)
        moving = args.mode == "drive"
        record("episode_start", pose=pose, joints_rad=joints, motor_output=moving, hardware_time_scale=scale)
        start = time.monotonic()
        tick = 0
        settled_samples = 0
        last_feedback_stamp = None
        while True:
            elapsed = tick * PERIOD
            deadline = start + elapsed * scale
            trial_deadline = getattr(args, "trial_deadline", math.inf)
            if tick:
                time.sleep(max(0, min(deadline, trial_deadline) - time.monotonic()))
                joints = robot.read(timeout=remaining(trial_deadline, PERIOD))
                record("joint_feedback", joints_rad=joints)
            if moving and time.monotonic() - deadline >= hardware_period:
                raise TimeoutError("Late control cycle; stopping without catching up")
            request = dict(elapsed_s=elapsed, initial_cube_pose=pose, joints_rad=list(joints))
            request_started = time.monotonic()
            result = policy.request(request, remaining(trial_deadline, PERIOD if moving else 20))
            record("tick", input=request, policy=result, policy_response_s=time.monotonic() - request_started)
            if not moving:
                print(json.dumps(result, allow_nan=False))
                record("finished", reason="preview_only", motor_output=False)
                return
            stop_reason = stage_stop_reason(args.until, result["segment"])
            if stop_reason:
                if not robot.stop():
                    raise RuntimeError("Driver hold request could not be acknowledged")
                record("finished", reason=stop_reason, hold_acknowledged=True,
                       physical_success="unscored",
                       trial_elapsed_s=time.monotonic() - args.trial_start)
                return
            if result.get("is_final_segment"):
                goal = result["goal_joints_rad"]
                commanded_at_goal = all(abs(q - g) <= .02 for q, g in zip(result["cmd_rad"], goal, strict=True))
                measured_at_goal = all(abs(q - g) <= .025 for q, g in zip(joints, goal, strict=True))
                feedback_stamp = robot.feedback_stamp()
                if not (commanded_at_goal and measured_at_goal):
                    settled_samples = 0
                elif feedback_stamp is not None and feedback_stamp != last_feedback_stamp:
                    settled_samples += 1
                last_feedback_stamp = feedback_stamp
            if settled_samples >= 3 or elapsed >= result["planned_duration_s"]:
                held = robot.stop()
                if not held:
                    raise RuntimeError("Driver hold request could not be acknowledged")
                ended = complete_post_motion_hold(trial_deadline, record)
                reason = "terminal_target_reached" if settled_samples >= 3 else "planned_motion_ended"
                record("finished", reason=reason,
                       physical_success="unscored", hold_acknowledged=held,
                       post_motion_recording_complete=True, trial_elapsed_s=ended - args.trial_start)
                return
            if time.monotonic() >= deadline + hardware_period:
                raise TimeoutError("Policy missed hardware deadline; command discarded")
            # Sample the frozen 25-substep ramp at the start, middle and end.
            # The actual ROS position driver also applies its own rate limits.
            previous = result["previous_cmd_rad"]
            target = result["cmd_rad"]
            fraction = result["servo_fraction"]
            for step, subtime in ((1, 0.0), (13, 0.024), (25, 0.048)):
                time.sleep(max(0, deadline + subtime * scale - time.monotonic()))
                if time.monotonic() >= min(deadline + hardware_period, trial_deadline):
                    raise TimeoutError("Missed hardware command interval")
                mix = fraction * (1.0 - step / 25)
                command = [b + mix*(a-b) for a, b in zip(previous, target)]
                try:
                    robot.send(command)
                except (Exception, KeyboardInterrupt):
                    record("command_interrupted", command_rad=command, step=step,
                           segment=result["segment"], policy_elapsed_s=elapsed)
                    raise
                record("sent", command_rad=command, step=step,
                       segment=result["segment"], policy_elapsed_s=elapsed)
            tick += 1
            if tick * hardware_period >= args.duration:
                if not robot.stop():
                    raise RuntimeError("Driver hold request could not be acknowledged")
                if args.until == "full":
                    record("hold", hold_acknowledged=True)
                    raise TimeoutError("Diagnostic duration reached before the policy completed")
                record("finished", reason="duration_limit", physical_success="unscored",
                       hold_acknowledged=True, trial_elapsed_s=time.monotonic() - args.trial_start)
                return


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["sample", "preview", "prepare", "drive"], nargs="?", default="sample")
    parser.add_argument("--policy-python", default=os.environ.get("POLICY_PYTHON", sys.executable))
    parser.add_argument("--vision-python", default=os.environ.get("VISION_PYTHON", sys.executable))
    parser.add_argument("--capture", type=Path, default=ROOT/"examples/team_capture_202346.csv")
    config_dir = ROOT.parent / "config"
    parser.add_argument("--calibration", type=Path, default=config_dir/"camera.json")
    parser.add_argument("--camera-receipt", type=Path, default=config_dir/"camera.checked.json",
                        help="Passed physical reference check for this camera and calibration")
    camera = parser.add_mutually_exclusive_group()
    camera.add_argument("--source", help="CSI or numeric camera index; preview also accepts recorded video")
    camera.add_argument("--sensor-id", type=int)
    parser.add_argument("--device", help="YOLO device override, for example 0 or cpu")
    parser.add_argument("--retry-scanlines", action="store_true",
                        help="Preview trial: select boxes in the registered spawn area and retry raw misses with a vertical median")
    parser.add_argument("--robot-config", type=Path, default=config_dir/"robot.v1.json")
    parser.add_argument("--driver-speeds", type=Path, default=config_dir/"driver-speeds.json")
    parser.add_argument("--preparation", type=Path, default=config_dir/"preparation.json",
                        help="Measured and checked preparation route for this rig")
    parser.add_argument("--dry-run", action="store_true", help="Verify preparation without enabling motors")
    parser.add_argument("--evaluation", action="store_true", help="Enforce 30 seconds from the physical start signal")
    parser.add_argument("--until", choices=STAGES, default="approach",
                        help="Halt before closing, before carry, or follow the full policy")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--half-speed", action="store_true", help="Drive at twice the hardware interval while preserving the policy clock")
    parser.add_argument("--camera-timeout", type=float, default=90)
    parser.add_argument("--log-dir", type=Path, default=ROOT/"runs")
    args = parser.parse_args(argv)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    prefix = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-") + args.mode + "-"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.log_dir,
                                     prefix=prefix, suffix=".jsonl", delete=False) as log:
        print("Trial log:", log.name, file=sys.stderr)
        record = TrialJournal(log)
        record("attempt_start", mode=args.mode, until=args.until, half_speed=args.half_speed,
               evaluation=args.evaluation, camera_config=str(args.calibration),
               robot_config=str(args.robot_config), preparation=str(args.preparation) if args.preparation else None)
        try:
            validate_trial(args)
            run(args, record)
        except (Exception, KeyboardInterrupt) as exc:
            record.aborted(exc, args)
            print("Stopped:", str(exc) or type(exc).__name__, file=sys.stderr)
            return 130 if isinstance(exc, KeyboardInterrupt) else 1
    return 0


def validate_trial(args):
    if args.mode in ("prepare", "drive") and not args.preparation:
        raise ValueError("prepare and drive require --preparation")
    if args.dry_run and args.mode != "prepare":
        raise ValueError("--dry-run requires prepare mode")
    if args.evaluation and (args.mode != "drive" or args.until != "full"):
        raise ValueError("--evaluation requires drive --until full")
    if args.half_speed and args.mode != "drive":
        raise ValueError("--half-speed is a drive option")
    args.diagnostic = (args.mode == "drive" and args.half_speed and args.until == "full"
                       and not args.evaluation and args.duration > 30)
    maximum_duration = 2 * MAX_DIAGNOSTIC_POLICY_S if args.diagnostic else 30
    if not 0 < args.duration <= maximum_duration or not 0 < args.camera_timeout < math.inf:
        raise ValueError(f"duration must be (0,{maximum_duration:g}]; camera timeout must be finite and positive")
    period = PERIOD * (2 if args.half_speed else 1)
    if not math.isclose(args.duration / period, round(args.duration / period), abs_tol=1e-7):
        raise ValueError(f"duration must be a multiple of {period} seconds")
    if args.mode == "drive" and args.source and not (args.source.lower() == "csi" or args.source.isdigit()):
        raise ValueError("Drive requires a live camera")


if __name__ == "__main__":
    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    sys.exit(main())
