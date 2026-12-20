"""Check and optionally execute the planned open-gripper approach above a cube."""

import argparse
from contextlib import ExitStack
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

from driver_profile import validate_config_pair
from elbow_correction import ELBOW, MAX_TRIM, PERIOD, SETTLE_SECONDS, SETTLE_TOLERANCE, SPEED_FRACTION, ElbowSettle
from fix6_motion import STALL_S, advance, interpolate
from preparation import load_route
from robot_io import JOINTS, MESSAGE_TYPE, PREPARED_RAD, RobotIO, _numbers
from run_jetson import JsonProcess, TrialJournal, live_pose
from vision.check_camera import validate_receipt


ROOT = Path(__file__).resolve().parents[1]
TRIAL_SECONDS = 30
START_TOLERANCE = .005
POSITION_RECHECK_M = .0025
YAW_RECHECK_RAD = math.radians(3)
POST_HOLD_SECONDS = .7


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_pose(vision, options, record):
    last_reason = None

    def log_wait(event, **values):
        nonlocal last_reason
        if event == "camera_wait":
            last_reason = values.get("reason")
        record(event, **values)

    try:
        row = live_pose(vision, options, time.monotonic(), log_wait)
    except TimeoutError as exc:
        if last_reason and str(exc).startswith("No response from"):
            raise TimeoutError(f"Camera wait timed out (last status: {last_reason}). {exc}") from exc
        raise
    if row.get("inference_device") != "cuda:0":
        raise ValueError("Direct approach requires cube detection on cuda:0")
    pose = _numbers([row["x_m"], row["y_m"], row["yaw_rad"]], 3, "Camera cube pose")
    return pose, row


def validate_cube_unchanged(first, latest):
    x, y, yaw = first
    new_x, new_y, new_yaw = latest
    yaw_delta = (new_yaw - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
    if math.hypot(new_x - x, new_y - y) > POSITION_RECHECK_M or abs(yaw_delta) > YAW_RECHECK_RAD:
        raise ValueError("Cube moved during direct approach preflight")


def validate_measured_start(joints, robot):
    try:
        robot.validate_target(joints)
    except ValueError as exc:
        # Keep RobotIO as the authority. Include field diagnostics on rejection.
        angles = _numbers(joints, len(JOINTS), "Measured robot joints")
        for name, angle, (sign, offset, lower, upper, _) in zip(
            JOINTS, angles, robot.joints, strict=True,
        ):
            position = sign * (angle - offset)
            if not lower <= position <= upper:
                raise ValueError(
                    f"Measured start outside calibrated driver limits: {name} "
                    f"driver angle {position:.9f} rad, allowed [{lower:.9f}, {upper:.9f}] rad"
                ) from exc
        raise


def validate_start_unchanged(planned, current):
    for name, initial, actual in zip(JOINTS, planned, current, strict=True):
        delta = abs(actual - initial)
        if delta > START_TOLERANCE:
            raise RuntimeError(
                f"Robot moved after direct approach planning: {name} changed by "
                f"{delta:.9f} rad (limit {START_TOLERANCE} rad)"
            )


def wait_for_driver_graph(robot):
    """Wait for ROS name resolution before enabling any motion. Never trust placeholders."""
    deadline = time.monotonic() + 5
    expected = (robot.driver_node, MESSAGE_TYPE)
    unresolved = ("_NODE_NAMESPACE_UNKNOWN_/_NODE_NAME_UNKNOWN_", MESSAGE_TYPE)
    while True:
        node = robot._node
        state = [(robot._endpoint_name(ep), ep.topic_type)
                 for ep in node.get_publishers_info_by_topic(robot.feedback_topic)]
        targets = [(robot._endpoint_name(ep), ep.topic_type)
                   for ep in node.get_subscriptions_info_by_topic(robot.target_topic)]
        command_receivers = [(name, kind) for name, kind in targets
                             if not (kind == MESSAGE_TYPE and re.fullmatch(r"/field_joint_recorder_\d+", name))]
        publishers = node.count_publishers(robot.target_topic)
        if (len(state) > 1 or command_receivers.count(expected) > 1 or publishers != 0
                or any(ep not in (expected, unresolved) for ep in state + command_receivers)):
            raise RuntimeError(f"Conflicting ROS graph endpoints: feedback={state}, targets={targets}, "
                               f"target_publishers={publishers}")
        if state == [expected] and command_receivers == [expected]:
            return
        wait = deadline - time.monotonic()
        if wait <= 0:
            raise TimeoutError(f"Driver ROS endpoints missing or unresolved after 5s: "
                               f"feedback={state}, targets={targets}")
        robot._executor.spin_once(timeout_sec=min(.05, wait))


def checked_plan(start, pose, robot, profile, *, elbow_correction=False):
    request = json.dumps({"start_rad": start, "pose": pose, "elbow_correction": elbow_correction},
                         allow_nan=False)
    result = subprocess.run(
        [os.environ["POLICY_PYTHON"], "-B", str(ROOT / "app" / "direct_plan.py")],
        input=request, capture_output=True, text=True, timeout=30, cwd=ROOT,
        env=dict(os.environ, MUJOCO_GL="disable"),
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"Direct approach planner rejected the path: {detail}")
    return validate_plan(json.loads(result.stdout), start, robot, profile, elbow_correction)


def validate_plan(plan, start, robot, profile, elbow_correction):
    """Apply the same output checks to one-shot and resident planners."""
    commands = plan["commands_rad"]
    if (plan["period_s"] != PERIOD or not isinstance(commands, list) or not commands
            or PERIOD * len(commands) + SETTLE_SECONDS >= TRIAL_SECONDS
            or not isinstance(plan["summary"], dict)):
        raise ValueError("Invalid direct approach plan duration or format")
    goal = _numbers(plan["goal_rad"], len(JOINTS), "Direct approach goal")
    if not math.isclose(goal[-1], PREPARED_RAD[-1], rel_tol=0, abs_tol=1e-6):
        raise ValueError("Direct approach must end with an open gripper")
    previous = start
    for command in commands:
        command = _numbers(command, len(JOINTS), "Direct approach command")
        robot.validate_target(command)
        if command[-1] < previous[-1] - 1e-9:
            raise ValueError("Direct approach plan attempts to close the gripper")
        for name, target, before, specs in zip(JOINTS, command, previous, robot.joints, strict=True):
            max_delta = min(specs[-1], profile["max_vel_rad_s"][name] * PERIOD * SPEED_FRACTION)
            if abs(target - before) > max_delta + 1e-9:
                raise ValueError(f"Direct approach plan exceeds {name} joint command limit")
        previous = command
    if goal != previous:
        raise ValueError("Direct approach plan ends before the goal")
    validate_fix4_summary(plan["summary"], elbow_correction)
    return commands, goal, plan["summary"]


def validate_fix4_summary(summary, elbow_correction):
    limit = summary.get("start_elbow_rise_limit_rad")
    trim = summary.get("trim_checked_rad")
    if (summary.get("fix4_checked") is not True or type(limit) not in (int, float)
            or not math.isfinite(limit) or limit <= 0):
        raise ValueError("Direct approach lacks a checked fix4 start guard")
    if elbow_correction and (type(trim) not in (int, float) or trim != MAX_TRIM):
        raise ValueError("Direct approach lacks a checked elbow trim envelope")
    return limit


def wait_until(due, deadline):
    if due >= deadline:
        raise TimeoutError("Direct approach exceeded its time limit")
    now = time.monotonic()
    if now < due:
        time.sleep(due - now)
    now = time.monotonic()
    if now >= deadline:
        raise TimeoutError("Direct approach exceeded its time limit")
    if now >= due + PERIOD:
        raise TimeoutError("Late direct approach control cycle")


def follow_plan(robot, commands, goal, deadline, record, *, elbow=None, start_elbow_rad=None,
                start_elbow_rise_limit_rad=None, health_check=None, adaptive_start=None):
    path = [adaptive_start, *commands] if adaptive_start is not None else None
    progress = 0.
    last_stamp = stalled_since = None

    def guard_start(measured, stamp):
        rise = measured[ELBOW] - start_elbow_rad
        if rise > start_elbow_rise_limit_rad:
            record("direct_start_guard_rejected", elbow_rise_rad=rise,
                   limit_rad=start_elbow_rise_limit_rad, joints_rad=measured, feedback_stamp_ns=stamp)
            raise RuntimeError("Elbow rose beyond the checked approach envelope")

    guard = guard_start if start_elbow_rise_limit_rad is not None else None

    def send_at(command, due, limit, *, settling_since=None):
        nonlocal progress, last_stamp, stalled_since
        wait_until(due, limit)
        measured = robot.read(timeout=0)
        stamp = robot.feedback_stamp()
        sampled_at = time.monotonic()
        pending = command
        checked_at = time.monotonic() if settling_since is not None else None

        def before_publish(current, current_stamp):
            if health_check is not None:
                health_check()
            now = time.monotonic()
            if now >= limit or now >= due+PERIOD:
                raise TimeoutError("Direct approach command cycle expired before publishing")
            if settling_since is None:
                guard(current, current_stamp)
            elif elbow is not None and elbow.trigger is not None:
                errors = [q-g for q, g in zip(current, goal, strict=True)]
                if (errors[ELBOW] < -SETTLE_TOLERANCE
                        or any(abs(error) > SETTLE_TOLERANCE for i, error in enumerate(errors) if i != ELBOW)):
                    raise RuntimeError("Feedback left the correction envelope before publishing")

        try:
            if settling_since is None and guard is not None:
                guard(measured, stamp)
            if settling_since is None and path is not None:
                robot.feedback_age()
                if stamp is None or (last_stamp is not None and stamp < last_stamp):
                    raise RuntimeError("Invalid fix6 feedback timestamp")
                if stamp == last_stamp:
                    fraction = 0.
                else:
                    progress, fraction = advance(path, progress, measured)
                last_stamp = stamp
                if fraction < .05:
                    if stalled_since is None:
                        stalled_since = sampled_at
                    if sampled_at - stalled_since + PERIOD >= STALL_S:
                        raise TimeoutError("fix6 elbow progress stalled")
                else:
                    stalled_since = None
                pending = interpolate(path, progress)
                record("fix6_pace", progress=progress, fraction=fraction,
                       elbow_error_rad=pending[ELBOW]-measured[ELBOW], feedback_stamp_ns=stamp)
            if settling_since is not None and elbow is not None:
                pending = elbow.update(measured, stamp, checked_at-settling_since, robot.feedback_age())
            if guard is not None:
                robot.send(pending, before_publish=before_publish)
            else:
                robot.send(pending)
        except (Exception, KeyboardInterrupt) as exc:
            record("direct_command_interrupted", nominal_goal_rad=goal, command_rad=pending,
                   joints_rad=measured, feedback_stamp_ns=stamp, reason=str(exc) or type(exc).__name__)
            raise
        sent = time.monotonic()
        record("sent", command_rad=pending, joints_rad=measured, feedback_stamp_ns=stamp,
               sampled_monotonic_s=sampled_at, sent_monotonic_s=sent)
        if settling_since is not None:
            record("direct_settle_feedback", joints_rad=measured, feedback_stamp_ns=stamp,
                   nominal_goal_rad=goal, command_rad=pending, elapsed_s=checked_at-settling_since,
                   error_rad=[q-g for q, g in zip(measured, goal, strict=True)],
                   trim_rad=goal[ELBOW]-pending[ELBOW],
                   correction_started=elbow is not None and elbow.trigger is not None)
        if sent >= limit or sent >= due + PERIOD:
            raise TimeoutError("Direct approach command cycle overran its deadline")
        return sent, measured, stamp

    due = time.monotonic()
    while progress < len(commands):
        if path is None:
            command = commands[int(progress)]
            progress += 1.
            limit = deadline
        else:
            # Keep the existing settlement and hold budget even after slowing down.
            command = interpolate(path, progress)
            limit = deadline - SETTLE_SECONDS - 2. - (len(commands)-progress-1)*PERIOD
        sent, _, stamp = send_at(command, due, limit)
        due = sent + PERIOD
    settling_since = sent
    settle_deadline = min(settling_since + SETTLE_SECONDS, deadline)
    if elbow is not None:
        elbow.stamp = stamp
    count = 0
    while due < settle_deadline:
        sent, measured, new_stamp = send_at(goal, due, settle_deadline, settling_since=settling_since)
        if elbow is not None:
            if elbow.settled:
                return
        elif new_stamp is not None and new_stamp != stamp:
            if all(abs(q - target) <= SETTLE_TOLERANCE for q, target in zip(measured, goal, strict=True)):
                count += 1
            else:
                count = 0
            stamp = new_stamp
            if count >= 3:
                return
        due = sent + PERIOD
    raise TimeoutError("Direct approach hover did not settle within two seconds")


def observe_after_hold(robot, goal, deadline, record):
    """Read post-hold feedback within the trial deadline without publishing."""
    started = time.monotonic()
    end = min(started+POST_HOLD_SECONDS, deadline)
    stamp = robot.feedback_stamp()
    samples = 0
    in_band = True
    while time.monotonic()+PERIOD < end:
        time.sleep(PERIOD)
        if time.monotonic() >= end:
            break
        try:
            measured = robot.read(timeout=0)
        except (RuntimeError, TimeoutError) as exc:
            record("direct_post_hold_status", status="feedback_unavailable", detail=str(exc), samples=samples)
            return False
        fresh_stamp = robot.feedback_stamp()
        if fresh_stamp is None or fresh_stamp == stamp:
            continue
        stamp = fresh_stamp
        errors = [q-g for q, g in zip(measured, goal, strict=True)]
        sample_ok = all(abs(error) <= SETTLE_TOLERANCE for error in errors)
        samples += 1
        in_band &= sample_ok
        record("direct_post_hold_feedback", nominal_goal_rad=goal, joints_rad=measured,
               feedback_stamp_ns=stamp, elapsed_s=time.monotonic()-started,
               error_rad=errors, in_band=sample_ok)
    status = "out_of_band" if not in_band else "in_band_observed" if samples else "no_fresh_feedback"
    record("direct_post_hold_status", status=status, samples=samples, elapsed_s=time.monotonic()-started)
    return bool(in_band and samples >= 3 and time.monotonic()-started >= .60)


def preflight_config(record):
    config = ROOT / "config"
    camera = config / "camera.json"
    receipt = config / "camera.checked.json"
    driver = config / "driver.joints.yaml"
    speeds = config / "driver-speeds.json"
    mapping = config / "robot.v1.json"
    route = config / "preparation.json"
    direct_profile = ROOT / "app" / "direct_profile.json"
    weight = ROOT / "app" / "motion_001" / "policy.npz"
    hashes = {path: digest(path) for path in (camera, receipt, driver, speeds, mapping, route, direct_profile, weight)}
    robot_config = json.loads(mapping.read_bytes())
    binding = robot_config["commissioning"]
    if (robot_config["calibrated"] is not True or binding["policy_sha256"] != hashes[weight]
            or binding["camera_config_sha256"] != hashes[camera]
            or binding["driver_config_sha256"] != hashes[driver]):
        raise ValueError("Direct approach requires the commissioned policy, camera and driver configuration")
    subprocess.run([sys.executable, "-B", str(ROOT / "bootstrap" / "check_gpu_receipt.py")],
                   check=True, timeout=20)
    validate_receipt(receipt, camera, required_device="0")
    expected = validate_config_pair(driver, speeds)
    # Verify the rig configuration, without using the preparation route as a target.
    load_route(route, mapping, speeds)
    record("camera_field_check", receipt=str(receipt), sha256=hashes[receipt])
    return hashes, expected


def verify_driver(robot, hashes, expected, record):
    driver = ROOT / "config" / "driver.joints.yaml"
    wait_for_driver_graph(robot)
    robot.read(timeout=2)
    running = robot.verify_driver_profile(hashes[driver])
    if (running["config_path"] != str(driver.resolve()) or any(
            expected[key] != running[key] for key in ("sha256", "control_hz", "publish_hz", "max_vel_rad_s"))):
        raise ValueError("Running driver profile differs from the commissioned baseline")
    record("driver_profile", profile=running)
    return running


def execute_hover(robot, start, commands, goal, summary, running, correction, args, record,
                  *, vision=None, health_check=None):
    """Execute only an approved, rechecked, open-gripper approach."""
    with ExitStack() as cleanup:
        if time.monotonic() + PERIOD * len(commands) + SETTLE_SECONDS + 2 >= args.trial_deadline:
            raise TimeoutError("Insufficient time for direct approach and its settling check")
        rise_limit = validate_fix4_summary(summary, correction)
        adaptive = summary.get("fix6", False)
        if type(adaptive) is not bool or (adaptive and not correction):
            raise ValueError("Invalid fix6 correction mode")
        elbow = None
        if correction:
            low, high, steps = zip(*(
                (*sorted((sign*lower+offset, sign*upper+offset)), step)
                for sign, offset, lower, upper, step in robot.joints
            ), strict=True)
            elbow = ElbowSettle(start, goal, (low, high, steps), running["max_vel_rad_s"]["elbow_flex"],
                                robot.max_age, enabled=True)
        record("direct_correction_config", requested=correction, start_elbow_rise_limit_rad=rise_limit,
               trim_checked_rad=summary.get("trim_checked_rad"))
        if vision is not None:
            vision.proc.terminate()
        if health_check is not None:
            health_check()
        record("trial_start", start_monotonic_s=args.trial_start, evaluation=False)
        cleanup.callback(robot.stop)
        actual = robot.arm(checked_start=start, deadline=args.trial_deadline)
        record("torque_acknowledged", joints_rad=actual)
        follow_plan(robot, commands, goal, args.trial_deadline, record, elbow=elbow,
                    start_elbow_rad=start[ELBOW], start_elbow_rise_limit_rad=rise_limit,
                    health_check=health_check, adaptive_start=start if adaptive else None)
        if elbow is not None and elbow.trigger is not None:
            ack = robot.hold_settled(goal, args.trial_deadline)
            record("direct_settled_hold_ack", **ack)
            if not observe_after_hold(robot, goal, args.trial_deadline, record):
                raise RuntimeError("Failed to verify corrected pose after handoff")
            robot.finish_settled_hold()
        else:
            if not robot.stop():
                raise RuntimeError("Driver hold request could not be acknowledged")
            if correction and not observe_after_hold(robot, goal, args.trial_deadline, record):
                raise RuntimeError("Failed to verify nominal pose after hold")
        record("finished", reason="direct_hover_reached", hold_acknowledged=True,
               trial_elapsed_s=time.monotonic() - args.trial_start)


def run(args, record):
    hashes, expected = preflight_config(record)
    camera = ROOT / "config" / "camera.json"
    mapping = ROOT / "config" / "robot.v1.json"
    with ExitStack() as cleanup:
        robot = cleanup.enter_context(RobotIO(mapping, enable_motion=args.execute))
        running = verify_driver(robot, hashes, expected, record)
        vision = JsonProcess(
            os.environ["VISION_PYTHON"], "vision/live_pose.py", "--calibration", camera,
            "--device", "0", "--include-frame",
        )
        cleanup.callback(vision.close)
        args.mode = "drive"
        pose, frame = checked_pose(vision, args, record)
        record("camera_snapshot", **frame)
        start = robot.read(timeout=1)
        record("joint_feedback", joints_rad=start)
        validate_measured_start(start, robot)
        correction = getattr(args, "elbow_correction", False)
        if correction:
            if running.get("fix4_settled_hold") is not True:
                raise RuntimeError("Use the matching fix4 driver for elbow correction")
            robot.prepare_settled_hold()
        commands, goal, summary = checked_plan(start, pose, robot, running, elbow_correction=correction)
        record("direct_path_checked", joints_rad=start, goal_rad=goal, summary=summary,
               commands_rad=commands, planned_s=PERIOD * len(commands))
        print(json.dumps({
            "start_rad": start, "cube_xy_m_yaw_rad": pose, "goal_rad": goal,
            "planned_motion_s": PERIOD * len(commands), "checked_path": summary,
        }, ensure_ascii=False, indent=2), flush=True)
        if args.execute:
            if not sys.stdin.isatty():
                raise RuntimeError("Run the direct approach from an interactive terminal")
            confirmation = input("Confirm the full physical path is clear and type MOVE for motion above the cube > ")
            if confirmation.strip() != "MOVE":
                raise ValueError("Direct approach was not confirmed")
        args.trial_start = time.monotonic()
        args.trial_deadline = args.trial_start + TRIAL_SECONDS
        latest_pose, latest_frame = checked_pose(vision, args, record)
        validate_cube_unchanged(pose, latest_pose)
        latest_frame.pop("image_jpeg_b64", None)
        record("camera_recheck", **latest_frame)
        current = robot.read(timeout=1)
        record("direct_start_recheck", joints_rad=current, planned_start_rad=start,
               tolerance_rad=START_TOLERANCE)
        validate_measured_start(current, robot)
        validate_start_unchanged(start, current)
        if any(digest(path) != value for path, value in hashes.items()):
            raise ValueError("Configuration changed during direct approach preflight")
        if time.monotonic() - latest_frame["stamp_monotonic_s"] > .5:
            raise TimeoutError("Cube observation expired during direct approach preflight")
        if not args.execute:
            record("finished", reason="direct_dry_run", motor_output=False)
            print("Direct approach dry run passed", flush=True)
            return
        execute_hover(robot, start, commands, goal, summary, running, correction, args, record,
                      vision=vision)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--elbow-correction", action="store_true",
                        help="Check and optionally enable feedback-based elbow trim during open-hover settling")
    args = parser.parse_args(argv)
    args.camera_timeout = 20
    args.log_dir.mkdir(parents=True, exist_ok=True)
    prefix = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-direct-")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.log_dir,
                                     prefix=prefix, suffix=".jsonl", delete=False) as log:
        print("Trial log:", log.name, file=sys.stderr, flush=True)
        record = TrialJournal(log)
        record("attempt_start", mode="direct_approach", motor_output_requested=args.execute)
        try:
            run(args, record)
        except (Exception, KeyboardInterrupt) as exc:
            record.aborted(exc, args)
            print("Stopped:", str(exc) or type(exc).__name__, file=sys.stderr, flush=True)
            return 130 if isinstance(exc, KeyboardInterrupt) else 1
    return 0


if __name__ == "__main__":
    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    sys.exit(main())
