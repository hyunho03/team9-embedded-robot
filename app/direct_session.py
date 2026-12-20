"""Interactive fixed-cube trials. START is valid for exactly one fresh request."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from types import SimpleNamespace

import direct_run as direct
import p2_alignment
from elbow_correction import ELBOW, TICK
from field_trial import DIRECT_STAGES, save_attempt
from robot_io import RobotIO, _numbers
from run_jetson import TrialJournal, remaining
from session_planner import SessionPlanner
from session_recorder import SessionRecorder
from session_vision import SessionVision


ROOT = Path(__file__).resolve().parents[1]


class TrialLog(TrialJournal):
    """Record transport and movement separately, using the coordinator clock."""
    def __init__(self, stream, trial_id):
        super().__init__(stream)
        self.trial_id = trial_id
        self.times = {}
        self.origin = None
        self.initial_stamp = None
        self.last_send = None
        self.max_interval = 0.

    def __call__(self, event, **data):
        data["trial_id"] = self.trial_id
        if event == "torque_acknowledged":
            self.origin = data["joints_rad"][ELBOW]
            self.times[event] = time.monotonic()
        if event == "sent":
            stamp = data["sent_monotonic_s"]
            if self.last_send is None:
                self.times["first_command"] = stamp
                self.initial_stamp = data["feedback_stamp_ns"]
            else:
                self.max_interval = max(self.max_interval, stamp-self.last_send)
                if (self.origin is not None and "first_joint_change" not in self.times
                        and data["feedback_stamp_ns"] > self.initial_stamp
                        and abs(data["joints_rad"][ELBOW]-self.origin) >= 2*TICK-1e-12):
                    self.times["first_joint_change"] = data["sampled_monotonic_s"]
            self.last_send = stamp
        super().__call__(event, **data)

    def mark(self, name, **data):
        self.times[name] = time.monotonic()
        self(name, **data)
        return self.times[name]

    def metrics(self):
        def interval(start, end):
            if start in self.times and end in self.times:
                return self.times[end]-self.times[start]
        return dict(times_monotonic_s=self.times,
                    request_to_plan_s=interval("trial_requested", "plan_ready"),
                    request_to_prompt_s=interval("trial_requested", "approval_prompt"),
                    human_wait_s=interval("approval_prompt", "approved"),
                    approval_to_command_s=interval("approved", "first_command"),
                    approval_to_change_s=interval("approved", "first_joint_change"),
                    request_to_command_s=interval("trial_requested", "first_command"),
                    request_to_change_s=interval("trial_requested", "first_joint_change"),
                    max_command_interval_s=self.max_interval if self.last_send is not None else None,
                    movement_axis="elbow_flex", movement_threshold_rad=2*TICK)


def prompt(message):
    """Never accept queued terminal input as approval for a future plan."""
    import termios
    if not sys.stdin.isatty():
        raise RuntimeError("A local interactive terminal is required")
    termios.tcflush(sys.stdin, termios.TCIFLUSH)
    return input(message).strip()


def fresh_start(robot, deadline):
    # A pending sample captured before approval is not a new confirmation.
    started = time.monotonic()
    end = min(deadline, started+1.)
    previous = robot.feedback_stamp()
    while time.monotonic() < end:
        sample = robot.read(timeout=remaining(end, 1.))
        stamp = robot.feedback_stamp()
        age = robot.feedback_age()
        if (type(stamp) is int and stamp > 0 and (previous is None or stamp > previous)
                and 0. <= age <= min(robot.max_age, time.monotonic()-started)):
            return sample
        time.sleep(.002)
    raise TimeoutError("No fresh joint feedback after approval")


def check_files(hashes):
    for path, expected in hashes.items():
        if direct.digest(path) != expected:
            raise RuntimeError(f"Session configuration changed: {path.name}. Restart the session.")


def run_request(options, rig, record, recorder, trial):
    """Called once immediately after the operator enters START."""
    requested = trial.requested_at
    record.times["trial_requested"] = requested
    record("trial_requested", mode=options.mode, stage=options.stage, requested_monotonic_s=requested)
    execute = options.stage == "direct-hover"
    demo = options.mode == "demo"
    if demo and execute:
        record.times["approved"] = requested
        record("approved", source="START", approved_monotonic_s=requested)
    trial.trial_start = requested
    trial.trial_deadline = requested+direct.TRIAL_SECONDS

    def health():
        recorder.check()
        rig.vision.check()
        rig.planner.check()

    recorder.check(min_remaining=direct.TRIAL_SECONDS)
    health()
    frame = rig.vision.snapshot(record.trial_id, requested, remaining(trial.trial_deadline, 20.), record)
    if frame["trial_id"] != record.trial_id:
        raise RuntimeError("Vision output belongs to another trial")
    pose = _numbers([frame["x_m"], frame["y_m"], frame["yaw_rad"]], 3, "Camera cube pose")
    record.mark("camera_snapshot", **frame)
    alignment = None
    if getattr(options, "p2_align", False):
        if demo or not getattr(options, "fix7", False):
            raise ValueError("P1/P2 alignment requires --fix7 --mode dev")
        p2_alignment.require_camera(rig.hashes.get(ROOT/"config/camera.json"))
        model_pose = p2_alignment.to_model(pose)
        alignment = p2_alignment.describe(record.trial_id, pose, model_pose)
        record("p2_alignment", alignment=alignment)
        p2_alignment.write_sidecar(trial.motion_dir, alignment)
        pose = model_pose
    robot = rig.robot
    start = robot.read(timeout=remaining(trial.trial_deadline, 1.))
    direct.validate_measured_start(start, robot)
    record("joint_feedback", joints_rad=start, feedback_stamp_ns=robot.feedback_stamp())
    request = dict(start_rad=start, pose=pose, elbow_correction=options.elbow_correction)
    adaptive = getattr(options, "fix6", False)
    if adaptive:
        request["fix6"] = True
    result = rig.planner.plan(record.trial_id, request, remaining(trial.trial_deadline, 30.))
    commands, goal, summary = direct.validate_plan(result, start, robot, rig.running, options.elbow_correction)
    if summary.get("fix6", False) is not adaptive:
        raise ValueError("Planner and session disagree on fix6 pacing")
    if summary.get("stage") != "open_hover" or summary.get("speed_fraction") != direct.SPEED_FRACTION:
        raise ValueError("Only the checked half-speed open hover is permitted")
    health()
    remaining(trial.trial_deadline, 1.)
    record.mark("plan_ready")
    record("direct_path_checked", joints_rad=start, pose=pose, goal_rad=goal, summary=summary,
           commands_rad=commands, planned_s=len(commands)*direct.PERIOD)
    output = dict(trial_id=record.trial_id, pose=pose, start_rad=start, goal_rad=goal, checked_path=summary)
    if alignment is not None:
        screen = p2_alignment.motion_screen(summary, start, goal)
        alignment["motion_screen"] = screen
        p2_alignment.write_sidecar(trial.motion_dir, alignment)
        record("p2_alignment_screen", **screen)
        output.update(raw_board_pose=alignment["raw_board_pose"], planner_model_pose=pose,
                      p2_alignment_motion_screen=screen,
                      p2_alignment_notice="Experimental planar fit; model clearances do not measure the real path.")
    print(json.dumps(output, ensure_ascii=False), flush=True)
    if execute and alignment is not None and not alignment["motion_screen"]["eligible"]:
        raise ValueError("; ".join(alignment["motion_screen"]["reasons"]))
    if execute and not demo:
        record.mark("approval_prompt")
        if prompt("Check the full path and fixed cube. MOVE to approve, Enter to cancel > ") != "MOVE":
            raise ValueError("Plan cancelled. A new START and new plan are required.")
        trial.trial_start = record.mark("approved", source="MOVE")
        trial.trial_deadline = trial.trial_start + direct.TRIAL_SECONDS
        recorder.check(min_remaining=direct.TRIAL_SECONDS)
        if alignment is not None:
            latest = rig.vision.snapshot(record.trial_id, trial.trial_start,
                                         remaining(trial.trial_deadline, 5.), record)
            if latest["trial_id"] != record.trial_id:
                raise RuntimeError("Vision confirmation belongs to another trial")
            latest_pose = _numbers([latest["x_m"], latest["y_m"], latest["yaw_rad"]], 3,
                                   "Camera cube confirmation")
            record("p2_cube_recheck", raw_board_pose=latest_pose, stamp_monotonic_s=latest["stamp_monotonic_s"])
            p2_alignment.to_model(latest_pose)
            direct.validate_cube_unchanged(alignment["raw_board_pose"], latest_pose)
    # The plan and original evidence always use the initial snapshot.
    health()
    current = fresh_start(robot, trial.trial_deadline)
    record.mark("direct_start_recheck", joints_rad=current, feedback_stamp_ns=robot.feedback_stamp(),
                planned_start_rad=start, tolerance_rad=direct.START_TOLERANCE)
    direct.validate_measured_start(current, robot)
    direct.validate_start_unchanged(start, current)
    check_files(rig.hashes)
    health()
    remaining(trial.trial_deadline, 1.)
    if not execute:
        record("finished", reason="direct_dry_run", motor_output=False)
        return
    direct.execute_hover(robot, start, commands, goal, summary, rig.running, options.elbow_correction,
                         trial, record, health_check=health)
    if getattr(options, "fix7", False):
        # The driver has already acknowledged the hold and released the publisher.
        # A diagnostics failure must not retry the motion or rewrite its outcome.
        try:
            from fix7_capture import capture
            photo = capture(rig, record, trial.motion_dir, frame, goal, ROOT/"config/camera.json", time)
            trial.capture_status = photo["status"]
            print("fix7 photo:", trial.capture_status, trial.motion_dir, photo.get("reason", ""), flush=True)
        except Exception as exc:
            trial.capture_status = "failed"
            print("fix7 photo failed:", exc, file=sys.stderr, flush=True)
        else:
            if alignment is not None:
                try:
                    p2_alignment.add_photo_comparison(trial.motion_dir, alignment, photo)
                except Exception as exc:
                    record("p2_alignment_report_failed", reason=str(exc))
                    print("P1/P2 comparison update failed:", exc, file=sys.stderr, flush=True)


def run_session(options, directory, log):
    def event(name, **fields):
        log.write(json.dumps(dict(event=name, monotonic_s=time.monotonic(), **fields),
                             ensure_ascii=False, allow_nan=False)+"\n")
        log.flush()

    execute = options.stage == "direct-hover"
    event("session_start", **vars(options))
    hashes, expected = direct.preflight_config(event)
    if getattr(options, "p2_align", False):
        p2_alignment.require_camera(hashes.get(ROOT/"config/camera.json"))
    for path in (ROOT/"app/vision/advanced_new.yaml", ROOT/"app/vision/week07_vision_control/models/advanced_new.pt",
                 ROOT/".runtime/vision/gpu-verified.json"):
        hashes[path] = direct.digest(path)
    with ExitStack() as stack:
        robot = stack.enter_context(RobotIO(ROOT/"config/robot.v1.json", enable_motion=execute))
        running = direct.verify_driver(robot, hashes, expected, event)
        if options.elbow_correction:
            if running.get("fix4_settled_hold") is not True:
                raise RuntimeError("Use the matching driver with settled hold support")
            robot.prepare_settled_hold()
        vision = SessionVision(os.environ["VISION_PYTHON"], ROOT/"config/camera.json",
                               evidence=getattr(options, "fix7", False))
        planner = SessionPlanner(os.environ["POLICY_PYTHON"])
        stack.callback(vision.close)
        stack.callback(planner.close)
        event("vision_ready", **vision.start())
        event("planner_ready", metadata=planner.start())
        check_files(hashes)
        rig = SimpleNamespace(robot=robot, running=running, hashes=hashes, vision=vision, planner=planner)
        event("session_ready", config_sha256={str(p.relative_to(ROOT)): h for p, h in hashes.items()})
        print(f"Session ready | {options.mode} | {options.stage} | fixed cube | {directory}", flush=True)
        index = 0
        while True:
            vision.check()
            planner.check()
            check_files(hashes)
            trial_id = f"{directory.name}_{index+1:04d}"
            folder = directory / f"trial_{index+1:04d}"
            (folder/"motion").mkdir(parents=True)
            recorder = SessionRecorder(ROOT, folder)
            report = dict(trial_id=trial_id, stage=options.stage, mode=options.mode, evaluation=False,
                          elbow_correction=options.elbow_correction, motor_output_requested=execute,
                          status="waiting", first_trial=index == 0)
            try:
                report.update(recorder.start())
                rig.running = direct.verify_driver(robot, hashes, expected, event)
                if rig.running != running:
                    raise RuntimeError("Driver profile changed during session")
                if execute and options.mode == "demo":
                    message = "Clear the path, keep cube fixed. START authorizes motor motion now. QUIT to exit > "
                else:
                    message = "Place cube and keep it fixed. START to plan, QUIT to exit > "
                while True:
                    answer = prompt(message)
                    if answer in ("START", "QUIT"):
                        break
                if answer == "QUIT":
                    report["status"] = "unused"
                    return
                index += 1
                trial = SimpleNamespace(requested_at=time.monotonic(), motion_dir=folder/"motion")
                with (folder/"motion"/"direct.jsonl").open("x", encoding="utf8") as stream:
                    record = TrialLog(stream, trial_id)
                    record("attempt_start", mode=options.mode, motor_output_requested=execute)
                    try:
                        run_request(options, rig, record, recorder, trial)
                        report["status"] = "completed"
                    except (Exception, KeyboardInterrupt) as exc:
                        record.aborted(exc, trial)
                        report.update(status="aborted", reason=str(exc) or type(exc).__name__)
                        print("Trial stopped:", report["reason"], file=sys.stderr)
                        if isinstance(exc, (KeyboardInterrupt, EOFError)):
                            raise
                    finally:
                        report.update(record.metrics())
                        if getattr(options, "fix7", False):
                            report["fix7_capture"] = getattr(trial, "capture_status", "not_requested")
            finally:
                report.update(recorder.close())
                if report["status"] == "completed" and (report["recorder_exit"] != 0
                                                        or len(report["field_archives"]) != 1):
                    report.update(status="failed", reason="Incomplete trial recording")
                save_attempt(folder, report)
                event("slot_closed", **report)
            print(f"{trial_id} | {report['status']} | {folder}", flush=True)
            if report["status"] == "failed":
                raise RuntimeError(report["reason"])


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", nargs="?", choices=DIRECT_STAGES, default="direct-check")
    parser.add_argument("--mode", choices=("dev", "demo"), default="dev")
    parser.add_argument("--elbow-correction", action="store_true")
    parser.add_argument("--fix6", action="store_true", help="Use adaptive H and checked elbow correction")
    parser.add_argument("--fix7", action="store_true", help="Use fix6 and capture post-hold photos and geometry")
    parser.add_argument("--p2-align", action="store_true", help="Test P1/P2 planar alignment in fix7 dev mode")
    options = parser.parse_args(argv)
    if options.p2_align and (not options.fix7 or options.mode != "dev"):
        parser.error("--p2-align requires --fix7 --mode dev")
    if options.fix7:
        options.fix6 = True
    if options.fix6:
        options.elbow_correction = True
    return options


def main(argv=None):
    import fcntl
    options = parse_options(argv)
    if not sys.stdin.isatty():
        raise RuntimeError("Run the session from an interactive terminal")
    logs = ROOT/"logs"
    logs.mkdir(exist_ok=True)
    with (logs/".trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prefix = "fix7_" if options.fix7 else ("fix6_" if options.fix6 else "fix5_")
        directory = Path(tempfile.mkdtemp(prefix=prefix, dir=logs))
        with (directory/"session.jsonl").open("x", encoding="utf8") as log:
            try:
                run_session(options, directory, log)
            finally:
                log.write(json.dumps(dict(event="session_closed", monotonic_s=time.monotonic()))+"\n")
    return 0


if __name__ == "__main__":
    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGHUP, terminate)
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        sys.exit(130)
