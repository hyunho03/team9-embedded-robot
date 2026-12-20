"""Run the Jetson camera checks without a ROS node or motor output."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import signal
from statistics import median
import sys
from tempfile import mkdtemp
import time

import check_camera


ROOT = Path(__file__).resolve().parents[2]


def run_registration(args, directory):
    """Preserve the previous receipt and register only this run's verified result."""
    receipt = ROOT / "config" / "camera.checked.json"
    if receipt.exists():
        receipt.replace(directory / "previous_camera.checked.json")
    args.output = directory / "camera_check.json"
    args.max_frames = 0
    result = check_camera.run_check(args)
    if result == 0:
        report = check_camera.validate_receipt(
            args.output, args.calibration, source=args.source, sensor_id=args.sensor_id,
            required_device="0",
        )
        check_camera.write_receipt(receipt, report)
        print(f"Registered: {receipt}", flush=True)
    return result


def start_registration(args, directory):
    import fcntl

    lock_path = ROOT / "logs" / ".camera-check.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another camera check is already running.") from None
        return run_registration(args, directory)


def benchmark(args, directory):
    report = {
        "status": "running",
        "requested_device": args.device,
        "camera_input": check_camera.camera_input(args.source, args.sensor_id),
        "frames": 0,
        "accepted_detections": 0,
        "longest_contiguous_detection_run": 0,
        "valid_fresh_poses": 0,
    }
    started = time.monotonic()
    gaps = []
    inference_times = []
    counts = Counter()
    previous = None
    contiguous = 0
    try:
        from live_pose import StablePose, load_calibration, pose_frames
        from vision_common import inference_environment

        report["environment"] = inference_environment(args.device)
        report["camera_sha256"] = check_camera.sha256(args.calibration)
        estimator = StablePose(*load_calibration(args.calibration))
        if estimator.status != "registered":
            raise ValueError("Benchmark requires a registered robot-frame camera calibration.")
        with (directory / "frames.jsonl").open("w", encoding="utf-8", buffering=1) as log:
            with closing(pose_frames(args, estimator)) as frames:
                for row in frames:
                    stamp = row["stamp_monotonic_s"]
                    gap = None if previous is None else stamp - previous
                    previous = stamp
                    finished = time.monotonic()
                    age = finished - stamp
                    log.write(json.dumps({**row, "gap_s": gap, "pose_age_s": age}, allow_nan=False) + "\n")
                    counts[row["reason"]] += 1
                    if row["reason"] in {"camera_disconnected", "end_of_video"}:
                        raise RuntimeError(f"Camera capture stopped: {row['reason']}")
                    report["frames"] += 1
                    if gap is not None:
                        gaps.append(gap)
                    inference_times.append(row["inference_s"])
                    report["inference_device"] = row["inference_device"]
                    if gap is not None and (gap <= 0 or gap > 0.5):
                        contiguous = 0
                    if row["cube_accepted"]:
                        contiguous += 1
                        report["accepted_detections"] += 1
                        report["longest_contiguous_detection_run"] = max(
                            contiguous, report["longest_contiguous_detection_run"],
                        )
                    else:
                        contiguous = 0
                    if row["valid"] and 0 <= age <= 0.5:
                        report["valid_fresh_poses"] += 1
                        report.setdefault("first_fresh_pose_s", finished - started)
                    if finished - started >= args.timeout:
                        break
        report["status"] = "passed" if report["valid_fresh_poses"] else "no_fresh_pose"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
    report.update(
        elapsed_s=time.monotonic() - started,
        median_frame_gap_s=median(gaps) if gaps else None,
        gaps_over_0_5_s=sum(gap > 0.5 for gap in gaps),
        median_inference_s=median(inference_times) if inference_times else None,
        reasons=dict(counts),
    )
    check_camera.write_receipt(directory / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
    return {"passed": 0, "no_fresh_pose": 1, "failed": 2, "interrupted": 130}[report["status"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("benchmark", "check", "debug"):
        command = commands.add_parser(name)
        command.add_argument("--calibration", type=Path, default=ROOT / "config" / "camera.json")
        source = command.add_mutually_exclusive_group()
        source.add_argument("--source", help="CSI or a live camera index. Debug also accepts a video.")
        source.add_argument("--sensor-id", type=int)
        command.add_argument("--device", choices=("0",) if name == "check" else ("0", "cpu"),
                             default="0")
        command.add_argument("--timeout", type=float, default=30 if name != "debug" else 120)
        if name != "check":
            command.add_argument("--max-frames", type=int, default=60 if name == "benchmark" else 120)
        if name == "debug":
            command.add_argument("--show", action="store_true")
            command.add_argument("--inspect-misses", action="store_true")
            command.add_argument("--retry-scanlines", action="store_true")
            command.set_defaults(zip=True)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if args.command != "check" and not 1 <= args.max_frames <= 3600:
        parser.error("--max-frames must be between 1 and 3600")
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    directory = Path(mkdtemp(prefix=f"camera_{args.command}_{stamp}_", dir=logs))
    print(f"Camera logs: {directory}", flush=True)
    try:
        if args.command == "check":
            return start_registration(args, directory)
        if args.command == "benchmark":
            return benchmark(args, directory)
        from diagnose_cube import run_capture
        return run_capture(args, directory)
    except (Exception, KeyboardInterrupt) as error:
        check_camera.write_receipt(directory / "summary.json", {
            "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            "requested_device": args.device,
            "error": f"{type(error).__name__}: {error}",
        })
        print(f"Camera error: {type(error).__name__}: {error}", file=sys.stderr)
        return 130 if isinstance(error, KeyboardInterrupt) else 2


if __name__ == "__main__":
    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    sys.exit(main())
