#!/usr/bin/env python3
"""Record measured and commanded ROS joint angles on the Jetson. Subscription only."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import time

from robot_io import JOINTS, ordered_positions


ROOT = Path(__file__).resolve().parent
FS_CLOCK_TOLERANCE_NS = 2 * 10**9


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def snapshot(args):
    config = json.loads(args.robot_config.read_text(encoding="utf-8"))
    for name in JOINTS:
        row = config["joints"][name]
        if row["sign"] not in (-1, 1) or not math.isfinite(row["offset_rad"]):
            raise ValueError(f"Invalid sign/offset in {name}")
    if not math.isfinite(config["max_feedback_age_s"]) or config["max_feedback_age_s"] <= 0:
        raise ValueError("Invalid configured maximum feedback age")
    topics = [config["feedback_topic"], config["target_topic"]]
    if not all(isinstance(topic, str) and topic.startswith("/") for topic in topics) or topics[0] == topics[1]:
        raise ValueError("Expected two distinct absolute ROS topics")
    calibration = json.loads(args.calibration.read_text(encoding="utf-8")) if args.calibration else None
    weight = ROOT / "motion_001" / "policy.npz"
    return dict(schema="field_log_v1", joint_names=list(JOINTS),
                robot_config=config, robot_config_path=str(args.robot_config.resolve()),
                camera_calibration=calibration,
                camera_calibration_path=str(args.calibration.resolve()) if args.calibration else None,
                policy_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),
                policy_hash_scope="local weight file identity, not evidence of policy execution",
                static_reference=args.static,
                annotations=dict(tip_gap_mm=args.tip_gap_mm,
                                 reference_model_joints_rad=args.reference_model_joints_rad,
                                 reference_source=args.reference_source,
                                 outcome=args.outcome, outcome_source="command_line" if args.outcome != "unscored" else None,
                                 video_ref=args.video_ref,
                                 failure_stage=args.failure_stage, failure_at_s=args.failure_at_s,
                                 note=args.note),
                annotation_scope="operator-supplied, whole capture; static physical labels require --static",
                rig_id=args.rig_id,
                started_utc=datetime.now(timezone.utc).isoformat(),
                started_unix_ns=time.time_ns(), started_monotonic_ns=time.monotonic_ns(),
                trial_log_dir=str(args.trial_log_dir.resolve()) if args.trial_log_dir else None,
                ros_domain_id=os.environ.get("ROS_DOMAIN_ID", "0"),
                rmw_implementation=os.environ.get("RMW_IMPLEMENTATION"),
                requested_duration_s=args.duration, motor_output=False)


def json_numbers(values):
    return [float(x) if math.isfinite(x) else None for x in values]


def make_event(stream, message, receipt_ros, receipt_mono, config, previous_stamp):
    stamp = message.header.stamp.sec * 10**9 + message.header.stamp.nanosec
    age = (receipt_ros - stamp) / 1e9
    issues = []
    if stamp <= 0:
        issues.append("missing_source_timestamp")
    elif age < -0.01:
        issues.append("future_source_timestamp")
    elif age > config["max_feedback_age_s"]:
        issues.append("stale_source_timestamp")
    if previous_stamp is not None and stamp <= previous_stamp:
        issues.append("nonincreasing_source_timestamp")
    driver = model = partial = None
    names = list(message.name)
    try:
        if stream == "target" and (not names or not set(names).issubset(JOINTS)):
            raise ValueError("Empty target or unknown target joint")
        if stream == "target" and any(not math.isfinite(x) for x in message.position):
            raise ValueError("Nonfinite target position")
        if stream == "target" and 0 < len(names) < len(JOINTS) and len(set(names)) == len(names) == len(message.position):
            partial = {name: config["joints"][name]["sign"] * x + config["joints"][name]["offset_rad"]
                       for name, x in zip(names, message.position)}
            issues.append("partial_target_not_full_vector")
        else:
            driver = list(ordered_positions(message))
            model = [config["joints"][name]["sign"] * value + config["joints"][name]["offset_rad"]
                     for name, value in zip(JOINTS, driver)]
        if not all(map(math.isfinite, model if partial is None else partial.values())):
            partial = None
            raise ValueError("Mapped position overflow")
    except ValueError as exc:
        model = None
        issues.append(str(exc))
    return dict(stream=stream, source_stamp_ns=stamp, receipt_ros_ns=receipt_ros,
                receipt_monotonic_ns=receipt_mono, frame_id=message.header.frame_id,
                raw_names=names, raw_position_rad=json_numbers(message.position),
                raw_velocity_rad_s=json_numbers(message.velocity), raw_effort=json_numbers(message.effort),
                driver_rad=driver, model_rad=model, partial_target=partial is not None,
                partial_model_by_name=partial, valid=not issues, issues=issues)


def subscribe(args, config, save):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState

    rclpy.init(args=[])
    node = None
    try:
        node = rclpy.create_node(f"field_joint_recorder_{os.getpid()}", enable_rosout=False)
        qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT)
        previous = {}
        def listen(stream, topic):
            def callback(msg):
                receipt_mono = time.monotonic_ns()
                receipt_ros = node.get_clock().now().nanoseconds
                event = make_event(stream, msg, receipt_ros, receipt_mono, config, previous.get(stream))
                previous[stream] = max(previous.get(stream, 0), event["source_stamp_ns"])
                save(event)
            node.create_subscription(JointState, topic, callback, qos)
        listen("feedback", config["feedback_topic"])
        listen("target", config["target_topic"])
        deadline = time.monotonic() + args.duration
        while rclpy.ok():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "completed"
            rclpy.spin_once(node, timeout_sec=min(remaining, .1))
        return "interrupted"
    except (KeyboardInterrupt, ExternalShutdownException):
        return "interrupted"
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def attach_trials(paths, destination, meta, summary):
    """Include only new coordinator logs originating during this capture, truncated to the window."""
    attached = []
    start = meta["started_monotonic_ns"] / 1e9
    end = summary["ended_monotonic_ns"] / 1e9
    for path in sorted(paths):
        # File timestamps may be rounded to coarse filesystem ticks. Inventory and the
        # event's monotonic clock remain strict; only filesystem wall time gets tolerance.
        if path.is_symlink() or not (meta["started_unix_ns"] - FS_CLOCK_TOLERANCE_NS
                                    <= path.stat().st_mtime_ns <= time.time_ns() + FS_CLOCK_TOLERANCE_NS):
            continue
        with path.open(encoding="utf-8") as f:
            lines = f.readlines()
        rows = []
        terminal = None
        for line in lines:
            if not line.endswith("\n"):
                break  # Writer may still be appending the last row.
            try:
                obj = json.loads(line)
            except ValueError:
                break
            if not isinstance(obj, dict):
                break
            stamp = obj.get("monotonic_s")
            legacy_abort = rows and stamp is None and obj.get("event") == "aborted"
            if not legacy_abort and (not isinstance(stamp, (int, float)) or not start <= stamp <= end):
                break
            if not rows and obj.get("event") not in ("attempt_start", "policy_start", "policy_ready", "trial_start"):
                break
            rows.append(line)
            if obj.get("event") in ("finished", "aborted"):
                terminal = obj["event"]
        if rows:
            directory = destination/"trial_logs"
            directory.mkdir(exist_ok=True)
            (directory/path.name).write_text("".join(rows), encoding="utf-8")
            attached.append(dict(path="trial_logs/"+path.name, rows=len(rows), terminal_event=terminal))
    return attached


def record(args):
    if args.trial_log_dir and not args.trial_log_dir.is_dir():
        raise ValueError(f"Trial log directory missing: {args.trial_log_dir}")
    previous = set(args.trial_log_dir.glob("*.jsonl")) if args.trial_log_dir else set()
    if args.single_trial and previous:
        raise ValueError("Use an empty coordinator log directory for --single-trial")
    if args.ready_file and args.ready_file.exists():
        raise ValueError(f"Ready marker already exists: {args.ready_file}")
    meta = snapshot(args)
    args.output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="field_", dir=args.output)).resolve()
    meta["session_id"] = directory.name
    driver_path = args.driver_config
    if not driver_path:
        try:
            from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
        except ImportError:
            pass
        else:
            try:
                driver_path = Path(get_package_share_directory("week09_mujoco_ros"))/"config"/"joints.yaml"
            except PackageNotFoundError:
                pass
    if driver_path and driver_path.is_file():
        driver_bytes = driver_path.read_bytes()
        (directory/"driver_joints.yaml").write_bytes(driver_bytes)
        meta["driver_config"] = dict(path=str(driver_path.resolve()), file="driver_joints.yaml",
                                     sha256=hashlib.sha256(driver_bytes).hexdigest())
    elif args.driver_config:
        raise ValueError(f"Driver config missing: {args.driver_config}")
    else:
        meta["driver_config"] = None
    print("Recording directory:", directory, flush=True)
    write_json(directory/"metadata.json", meta)
    counts = Counter(feedback=0, target=0)
    valid = counts.copy()
    issue_counts = Counter()
    error = None
    status = "error"
    with (directory/"events.jsonl").open("w", encoding="utf-8") as events:
        def save(row):
            events.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            events.flush()
            counts[row["stream"]] += 1
            valid[row["stream"]] += int(row["valid"])
            issue_counts.update(row["issues"])
            if args.ready_file and row["stream"] == "feedback" and row["valid"] and valid["feedback"] == 1:
                with args.ready_file.open("x", encoding="utf-8") as marker:
                    marker.write(directory.name + "\n")
        try:
            status = subscribe(args, meta["robot_config"], save)
        except KeyboardInterrupt:
            status = "interrupted"
        except Exception as exc:
            error = str(exc)
    if not valid["feedback"] and status in ("completed", "interrupted"):
        status = "no_valid_feedback"
    summary = dict(status=status, counts=dict(counts), valid=dict(valid), issue_counts=dict(issue_counts),
                   error=error, ended_utc=datetime.now(timezone.utc).isoformat(), motor_output=False,
                   ended_unix_ns=time.time_ns(), ended_monotonic_ns=time.monotonic_ns(),
                   trial_logs=[], association_basis="new coordinator files in selected directory with matching monotonic start and wall mtime; rows within window, not proof of ROS command origin")
    paths = set(args.trial_log_dir.glob("*.jsonl")) - previous if args.trial_log_dir else set()
    file_count = len(paths)
    if paths and not (args.single_trial and file_count > 1):
        summary["trial_logs"] = attach_trials(paths, directory, meta, summary)
    trial_complete = True
    if args.single_trial:
        log_count = len(summary["trial_logs"])
        if file_count > 1:
            log_status = "ambiguous"
        elif not file_count:
            log_status = "missing"
        elif not log_count or summary["trial_logs"][0]["terminal_event"] is None:
            log_status = "incomplete"
        else:
            log_status = "complete"
        summary["trial_log_status"] = log_status
        trial_complete = log_status == "complete"
    if args.ask_outcome and valid["feedback"] and status in ("completed", "interrupted"):
        print("Recording stopped. Observer outcome [s=success / f=failure / Enter=unscored]:", flush=True)
        try:
            answer = input().strip().lower()
        except (EOFError, KeyboardInterrupt):
            answer = ""
        outcome = {"s": "success", "success": "success", "f": "failure", "failure": "failure"}.get(answer, "unscored")
        annotations = meta["annotations"]
        annotations.update(outcome=outcome, outcome_source="post_capture_observer" if outcome != "unscored" else None)
        if outcome == "failure":
            try:
                annotations["failure_stage"] = input("Observed failure stage [optional]: ").strip() or None
                elapsed = input("Approx. seconds after trial start [optional]: ").strip()
                if elapsed:
                    value = float(elapsed)
                    if math.isfinite(value) and value >= 0:
                        annotations["failure_at_s"] = value
            except (ValueError, EOFError, KeyboardInterrupt):
                pass
        write_json(directory/"metadata.json", meta)
    summary["outcome"] = meta["annotations"]["outcome"]
    write_json(directory/"summary.json", summary)
    archive = shutil.make_archive(str(directory), "zip", directory.parent, directory.name)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print("Field ZIP:", archive, flush=True)
    return 0 if status in ("completed", "interrupted") and valid["feedback"] and trial_complete else 1


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--duration", type=float, default=15, help="Recording duration in seconds")
    p.add_argument("--output", type=Path, default=ROOT/"runs"/"field")
    p.add_argument("--rig-id", help="Operator-chosen stable identifier for this arm and mounting")
    p.add_argument("--robot-config", type=Path, default=ROOT/"robot.example.json")
    p.add_argument("--driver-config", type=Path, help="Installed week9 joints.yaml (defaults to ROS package discovery)")
    p.add_argument("--calibration", type=Path, help="Camera calibration JSON to snapshot")
    p.add_argument("--trial-log-dir", type=Path, help="Collect new coordinator JSONL files started here during recording")
    p.add_argument("--single-trial", action="store_true", help="Require one complete trial in a dedicated log directory")
    p.add_argument("--ready-file", type=Path, help="Write a new marker after the recorder receives its first valid feedback")
    p.add_argument("--static", action="store_true", help="Operator confirms this pose stays fixed throughout")
    p.add_argument("--tip-gap-mm", type=float, help="Measured lowest fingertip clearance above the board")
    p.add_argument("--reference-model-joints-rad", type=float, nargs=6,
                   help="Independently established six model angles for this same static pose, in JOINTS order")
    p.add_argument("--reference-source", help="Physical fixture or independent measurement defining the reference angles")
    outcome = p.add_mutually_exclusive_group()
    outcome.add_argument("--outcome", choices=("success", "failure", "unscored"), default="unscored")
    outcome.add_argument("--ask-outcome", action="store_true", help="Prompt observer to score the trial after capturing")
    p.add_argument("--video-ref", help="Filename or label for companion video stored separately")
    p.add_argument("--failure-stage", help="Observed failure stage, used with --outcome failure")
    p.add_argument("--failure-at-s", type=float, help="Observed seconds after trial start, used with --outcome failure")
    p.add_argument("--note", default="")
    args = p.parse_args(argv)
    if not math.isfinite(args.duration) or args.duration <= 0:
        p.error("Duration must be positive and finite")
    if args.single_trial and not args.trial_log_dir:
        p.error("--single-trial requires --trial-log-dir")
    if (args.failure_stage or args.failure_at_s is not None) and args.outcome != "failure":
        p.error("Failure annotations require --outcome failure")
    if args.failure_at_s is not None and (not math.isfinite(args.failure_at_s) or args.failure_at_s < 0):
        p.error("Observed failure time must be finite and nonnegative")
    if (args.tip_gap_mm is not None or args.reference_model_joints_rad is not None) and not args.static:
        p.error("Physical pose labels require --static")
    if args.tip_gap_mm is not None and (not math.isfinite(args.tip_gap_mm) or args.tip_gap_mm < 0):
        p.error("Tip gap must be finite and nonnegative (use 0 for observed contact)")
    if args.reference_model_joints_rad and not all(map(math.isfinite, args.reference_model_joints_rad)):
        p.error("Reference joint angles must be finite")
    if args.reference_model_joints_rad and not (args.reference_source or "").strip():
        p.error("--reference-model-joints-rad requires --reference-source")
    return args


if __name__ == "__main__":
    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        sys.exit(record(parse_args()))
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(str(error))
