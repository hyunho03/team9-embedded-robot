"""Build a preparation route from stationary field recordings without moving the arm."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import BadZipFile

import numpy as np

from analyze_field import finite_vector, read_capture, stationary_reference
from commission import fingerprint
from policy_runner import POLICY_SHA256
from preparation import check_model_route, minimum_nominal_move_s
from robot_io import JOINTS, PREPARED_RAD, _numbers, ordered_positions


def captured_joints(path, config):
    metadata, summary, events = read_capture(path)
    identity = config["commissioning"]
    if (metadata.get("schema") != "field_log_v1" or metadata.get("static_reference") is not True
            or tuple(metadata.get("joint_names", ())) != JOINTS
            or summary.get("status") != "completed" or not metadata.get("session_id")):
        raise ValueError(f"{path}: expected a completed stationary six-joint field capture")
    if (metadata.get("rig_id") != identity["rig_id"]
            or (metadata.get("driver_config") or {}).get("sha256") != identity["driver_config_sha256"]
            or metadata.get("policy_sha256") != POLICY_SHA256):
        raise ValueError(f"{path}: capture rig, driver or policy differs from the commissioned arm")
    max_age = round(config["max_feedback_age_s"] * 1e9)
    measurements = []
    stamps = []
    for event in events:
        if event["stream"] != "feedback":
            continue
        stamp, received = event["source_stamp_ns"], event["receipt_ros_ns"]
        if (event.get("valid") is not True or event.get("issues") or stamp <= 0
                or not 0 <= received - stamp <= max_age):
            raise ValueError(f"{path}: feedback is stale or invalid")
        raw = ordered_positions(SimpleNamespace(name=event["raw_names"], position=event["raw_position_rad"]))
        if not np.array_equal(raw, finite_vector(event["driver_rad"])):
            raise ValueError(f"{path}: reordered feedback does not match raw ROS data")
        measurements.append(raw)
        stamps.append(stamp)
    if not measurements or not stationary_reference(stamps, np.ptp(measurements, axis=0), max_age, True):
        raise ValueError(f"{path}: need stable, stationary feedback")
    driver_angles = np.median(measurements, axis=0)
    converted = [
        float(config["joints"][name]["sign"] * angle + config["joints"][name]["offset_rad"])
        for name, angle in zip(JOINTS, driver_angles, strict=True)
    ]
    return converted, metadata["session_id"]


def build_route(config_path, speed_path, start, waypoints, tolerance, speed_fraction, duration, witness):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("calibrated") is not True or not config.get("commissioning"):
        raise ValueError("Use the commissioned v1 robot configuration")
    speed_profile = json.loads(speed_path.read_text(encoding="utf-8"))
    if speed_fraction is None:
        speed_fraction = .06 if speed_profile.get("profile") == "week6" else .25
    if not (len(waypoints) < 16 and 0 < tolerance <= .04 and 0 < speed_fraction <= .5 and 0 < duration <= 30):
        raise ValueError("Preparation waypoint count, start tolerance, speed fraction or duration is outside its bounds")
    captures = [captured_joints(path, config) for path in [start, *waypoints]]
    session_ids = [session_id for _, session_id in captures]
    if len(set(session_ids)) != len(session_ids):
        raise ValueError("Use a separate static capture for each preparation waypoint")
    # All recorded endpoint angles go through v1 even when the archive used a draft map.
    nominal, *intermediates = [angles for angles, _ in captures]
    caps = _numbers([speed_profile["max_vel_rad_s"][name] for name in JOINTS], 6, "driver speeds")
    if min(caps) <= 0:
        raise ValueError("Driver speeds must be positive")
    target_waypoints = [*intermediates, list(PREPARED_RAD)]
    travel = minimum_nominal_move_s(nominal, target_waypoints, [cap * speed_fraction for cap in caps])
    route = {
        "start_rad": nominal,
        "waypoints_rad": target_waypoints,
        "start_tolerance_rad": tolerance,
        "speed_fraction": speed_fraction,
        "max_duration_s": duration,
        "minimum_nominal_move_s": round(travel, 4),
        "verification_reference": witness,
        "verified_on_rig": bool(witness),
        "robot_config_sha256": fingerprint(config_path),
        "driver_speeds_sha256": fingerprint(speed_path),
        "capture_session_ids": session_ids,
    }
    return config, route


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--waypoints", type=Path, nargs="+", default=[])
    parser.add_argument("--robot-config", type=Path, required=True)
    parser.add_argument("--driver-speeds", type=Path, required=True)
    parser.add_argument("--start-tolerance-rad", type=float, default=.02)
    parser.add_argument("--speed-fraction", type=float,
                        help="Defaults to 0.25 for baseline or 0.06 for the week6 trial")
    parser.add_argument("--max-duration-s", type=float, default=20.)
    parser.add_argument("--verification-reference", help="Operator record of the entire route and its physical clearance")
    parser.add_argument("--output", type=Path, help="New route JSON. Refuses to overwrite.")
    parser.add_argument("--dry-run", action="store_true", help="Check proposed geometry offline and print a draft")
    args = parser.parse_args()
    witness = (args.verification_reference or "").strip()
    if not args.dry_run and (args.output is None or not witness):
        parser.error("Writing a route requires --output and --verification-reference")
    try:
        config, route = build_route(args.robot_config, args.driver_speeds, args.start, args.waypoints,
                                    args.start_tolerance_rad, args.speed_fraction, args.max_duration_s,
                                    None if args.dry_run else witness)
        check_model_route(config, route["start_rad"], route["waypoints_rad"])
        print(f"Nominal move time before settling: {route['minimum_nominal_move_s']:.3f} s "
              f"(limit {route['max_duration_s']:.3f} s)", file=sys.stderr)
        payload = json.dumps(route, ensure_ascii=False, indent=2, allow_nan=False)
        if args.dry_run:
            print(payload)
        else:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(payload + "\n")
            print(f"Saved preparation route to {args.output}")
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
        parser.exit(1, f"Preparation route failed: {error}\n")


if __name__ == "__main__":
    main()
