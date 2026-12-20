"""Check live cube poses against three measured references in the robot base frame."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import signal
import sys
from tempfile import NamedTemporaryFile
import time


VISION_CONFIG = Path(__file__).resolve().with_name("advanced_new.yaml")
DIAGONAL_DEG = math.degrees(math.atan2(1, 2))
REFERENCES = (
    (270.0, 0.0, 0.0),
    (300.0, -45.0, DIAGONAL_DEG),
    (300.0, 45.0, -DIAGONAL_DEG),
)
XY_TOLERANCE_MM = 8.0
YAW_TOLERANCE_DEG = 8.0


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def camera_input(source, sensor_id):
    if source is not None:
        source = str(source).lower()
        if source != "csi" and not (source.isascii() and source.isdecimal()):
            raise ValueError("Camera verification requires CSI or a live camera index")
    if sensor_id is not None and sensor_id < 0:
        raise ValueError("Camera sensor ID must be nonnegative")
    return {"source": source, "sensor_id": sensor_id}


def measurement(expected, observed):
    if len(observed) != 3 or not all(math.isfinite(value) for value in observed):
        raise ValueError("Expected finite measured X/Y/yaw")
    x, y, yaw = expected
    measured_x, measured_y, measured_yaw = observed
    xy_error = math.hypot(measured_x - x, measured_y - y)
    yaw_error = abs((measured_yaw - yaw + 45) % 90 - 45)
    return {
        "expected_xy_mm_yaw_deg": expected,
        "observed_xy_mm_yaw_deg": observed,
        "xy_error_mm": xy_error,
        "yaw_error_deg": yaw_error,
        "passed": xy_error <= XY_TOLERANCE_MM and yaw_error <= YAW_TOLERANCE_DEG,
    }


def validate_receipt(path, calibration_path, *, source=None, sensor_id=None, required_device=None):
    """Validate the successful field check without importing the vision runtime."""
    receipt = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(receipt, dict) or receipt.get("schema") != "camera_check_v1"
            or receipt.get("status") != "passed"):
        raise ValueError("Camera check did not pass. Run check_camera.py on the current setup")
    if required_device is not None:
        expected = "cuda:0" if required_device == "0" else required_device
        if receipt.get("inference_device") != expected:
            raise ValueError(f"Camera check must have run on {expected}. Run bash jetson.sh camera-check")
    if (receipt.get("camera_sha256") != sha256(Path(calibration_path))
            or receipt.get("vision_config_sha256") != sha256(VISION_CONFIG)
            or receipt.get("camera_input") != camera_input(source, sensor_id)):
        raise ValueError("Camera check is for a different calibration or camera input")
    measurements = receipt.get("measurements", [])
    if not isinstance(measurements, list) or len(measurements) != len(REFERENCES):
        raise ValueError("Camera check needs all three live placements")
    for reference, row in zip(REFERENCES, measurements, strict=True):
        try:
            accepted = (
                list(reference) == row["expected_xy_mm_yaw_deg"]
                and row["passed"] is True
                and measurement(reference, row["observed_xy_mm_yaw_deg"])["passed"]
            )
        except (KeyError, TypeError):
            accepted = False
        if not accepted:
            raise ValueError("Camera check has an invalid measurement or exceeded the tolerance")
    return receipt


def write_receipt(path, report):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            prefix=f".{path.name}.", delete=False) as stream:
        staging = Path(stream.name)
        try:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


def collect_frame(frames, timeout, pending):
    started = time.monotonic()
    for row in frames:
        pending["last_camera_status"] = row["reason"]
        if row["reason"] == "camera_disconnected":
            raise RuntimeError("Camera disconnected during verification")
        now = time.monotonic()
        if now >= started + timeout:
            raise TimeoutError(f"No fresh stable cube pose: {row['reason']}")
        if (row["valid"] and row["window_start_monotonic_s"] >= started
                and 0 <= now - row["stamp_monotonic_s"] <= 0.5):
            return row
    raise RuntimeError("Live camera stopped before a stable cube pose was available")


def check_placements(args, report):
    from live_pose import StablePose, load_calibration, pose_frames
    from vision_common import inference_environment

    report["camera_input"] = camera_input(args.source, args.sensor_id)
    report["camera_sha256"] = sha256(args.calibration)
    report["vision_config_sha256"] = sha256(VISION_CONFIG)
    report["environment"] = inference_environment(args.device)
    data, hull, status = load_calibration(args.calibration)
    if status != "registered" or data["size"] != [640, 480]:
        raise ValueError("Expected a registered 640x480 robot-frame camera calibration")
    estimator = StablePose(data, hull, status, require_spawn=False)
    with closing(pose_frames(args, estimator)) as frames:
        for index, expected in enumerate(REFERENCES, start=1):
            x, y, yaw = expected
            pending = {"expected_xy_mm_yaw_deg": expected}
            report["measurements"].append(pending)
            input(f"[{index}/{len(REFERENCES)}] 큐브 중심을 X={x:.0f}, Y={y:+.0f} mm, "
                  f"큐브 변을 yaw={yaw:+.3f}°에 놓고 손을 뗀 뒤 Enter를 누르세요. ")
            row = collect_frame(frames, args.timeout, pending)
            report["inference_device"] = row["inference_device"]
            observed = (row["x_m"] * 1000, row["y_m"] * 1000, math.degrees(row["yaw_rad"]))
            pending.update(measurement(expected, observed))
            pending["stamp_monotonic_s"] = row["stamp_monotonic_s"]
            pending["window_start_monotonic_s"] = row["window_start_monotonic_s"]
            result = "통과" if pending["passed"] else "허용 오차 초과"
            print(f"  X={observed[0]:.1f}, Y={observed[1]:+.1f} mm, yaw={observed[2]:+.1f}° "
                  f"중심 오차 {pending['xy_error_mm']:.1f} mm, "
                  f"각도 오차 {pending['yaw_error_deg']:.1f}° ({result})", flush=True)
            write_receipt(args.output, report)
    if (report["camera_sha256"] != sha256(args.calibration)
            or report["vision_config_sha256"] != sha256(VISION_CONFIG)):
        raise ValueError("Camera configuration changed while collecting the reference poses")


def run_check(args):
    report = {
        "schema": "camera_check_v1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "requested_device": args.device,
        "measurements": [],
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    try:
        check_placements(args, report)
        report["status"] = "passed" if all(row["passed"] for row in report["measurements"]) else "rejected"
    except KeyboardInterrupt:
        report.update(status="interrupted", error="Interrupted by operator")
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
    write_receipt(args.output, report)
    print(f"Camera check {report['status']}. Report: {args.output}", flush=True)
    if "error" in report:
        print(report["error"], file=sys.stderr)
    return {"passed": 0, "rejected": 1, "failed": 2, "interrupted": 130}[report["status"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source", help="Live camera index or CSI")
    source.add_argument("--sensor-id", type=int)
    parser.add_argument("--device", default="0", choices=("0", "cpu"))
    parser.add_argument("--timeout", type=float, default=30.0, help="Seconds per live capture after Enter")
    parser.set_defaults(max_frames=0)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    try:
        return run_check(args)
    except OSError as error:
        parser.exit(2, f"Camera check output: {error}\n")


if __name__ == "__main__":
    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    sys.exit(main())
