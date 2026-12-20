"""Register a verified ROS-to-model joint map for field trials."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import BadZipFile

import numpy as np

from check_driver import calibrated_limits
from fit_joint_map import fit, read_pose
from policy_runner import POLICY_SHA256
from robot_io import JOINTS, PREPARED_RAD


APP = Path(__file__).resolve().parent


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def driver_limits(path):
    root = APP.parent
    python = root / ".runtime" / "driver" / "bin" / "python"
    command = [
        str(python if python.is_file() else sys.executable), "-B", "-c",
        "import json, sys; sys.path.insert(0, sys.argv[1]); "
        "from arm_driver.hardware_interface import load_joint_config; "
        "config = load_joint_config(sys.argv[2]); "
        "print(json.dumps([config.joint_names, config.limit_rad]))",
        str(root / "bootstrap"), str(path.resolve()),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=15)
    if result.returncode:
        raise ValueError(f"Could not read installed driver limits: {result.stderr.strip()}")
    names, limits = json.loads(result.stdout)
    if len(names) != len(JOINTS) or set(names) != set(JOINTS):
        raise ValueError("Driver configuration does not define the six expected joints")
    return limits


def verify_driver_limits(config, installed):
    if set(installed) != set(JOINTS):
        raise ValueError("Driver configuration does not define the six expected joints")
    for name, endpoints in installed.items():
        row = config["joints"][name]
        draft = (row["min_rad"], row["max_rad"])
        limits = np.asarray(endpoints, dtype=float)
        if (limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]
                or not np.allclose(draft, limits, atol=5e-6, rtol=0)):
            raise ValueError(f"{name} draft limits differ from the installed driver's limit_rad")
        row["min_rad"], row["max_rad"] = map(float, limits)


def camera_fingerprint(path):
    payload = path.read_bytes()
    camera = json.loads(payload)
    if camera.get("frame") != "robot" or camera.get("axis_assumption"):
        raise ValueError("Use a camera calibration registered from measured G/I/A base coordinates")
    shapes = {"H": (3, 3), "uv": (9, 2), "refs_GIA_mm": (3, 2), "reference_residual_mm": (3,)}
    for name, shape in shapes.items():
        field = np.asarray(camera[name], dtype=float)
        if field.shape != shape or not np.isfinite(field).all():
            raise ValueError(f"Invalid camera calibration field {name}")
    g, i, a = np.asarray(camera["refs_GIA_mm"], dtype=float)
    orientation = np.linalg.det(np.stack([i - g, a - g]))
    corners = np.asarray(camera["uv"], dtype=float)[[0, 2, 8, 6]]
    edges = np.roll(corners, -1, axis=0) - corners
    turns = np.linalg.det(np.stack([edges, np.roll(edges, -1, axis=0)], axis=1))
    if (camera.get("size") != [640, 480] or "lens" not in camera
            or orientation <= 0 or not (np.all(turns > 0) or np.all(turns < 0))
            or np.linalg.matrix_rank(camera["H"]) != 3
            or np.any(np.asarray(camera["reference_residual_mm"]) < 0)):
        raise ValueError("Camera registration does not have a valid 640x480 base-frame geometry")
    return hashlib.sha256(payload).hexdigest()


def commission(train, holdout, tolerance, driver_path, camera_path, installed_limits):
    report = fit(train, holdout, tolerance)
    rejected = [
        f"{name} ({', '.join(row['reasons'])})" for name, row in report["joints"].items()
        if not row["accepted"]
    ]
    if rejected:
        raise ValueError("Independent pose checks failed: " + "; ".join(rejected))
    if report["policy_sha256"] != POLICY_SHA256:
        raise ValueError("Pose captures do not use the frozen motion_001 policy")
    if report["driver_config_sha256"] != fingerprint(driver_path):
        raise ValueError("Installed driver configuration differs from the recorded pose captures")
    config = copy.deepcopy(train[0].metadata["robot_config"])
    if config.get("calibrated") is not False:
        raise ValueError("Commissioning requires captures recorded against the uncalibrated draft map")
    if tuple(config["home_rad"]) != PREPARED_RAD:
        raise ValueError("Draft home radians differ from the frozen model ready pose")

    verify_driver_limits(config, installed_limits)
    for name, joint in config["joints"].items():
        match = report["joints"][name]
        joint.update(sign=match["sign"], offset_rad=match["offset_rad"])
    config["mapping_provenance"] = "Independent static reference fit and holdout checks"
    config["joint_fit"] = report
    return bind_config(config, report["rig_id"], report["driver_config_sha256"], camera_path)


def verified_identity(rig_id, driver_path, camera_path, installed_limits):
    rig_id = rig_id.strip()
    if not rig_id:
        raise ValueError("A nonempty rig ID is required for the verified identity map")
    if fingerprint(APP / "motion_001" / "policy.npz") != POLICY_SHA256:
        raise ValueError("Packaged policy does not match the frozen motion_001 policy")
    config = json.loads((APP / "robot.lab.draft.json").read_text(encoding="utf-8"))
    if set(installed_limits) != set(JOINTS):
        raise ValueError("Driver configuration does not define the six expected joints")
    for name in JOINTS:
        limits = np.asarray(installed_limits[name], dtype=float)
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError(f"{name} needs a valid installed driver limit_rad")
        lower, upper = map(float, limits)
        config["joints"][name].update(sign=1, offset_rad=0.0, min_rad=lower, max_rad=upper)
    config["mapping_provenance"] = "Operator-confirmed identity: ROS joint angles match motion_001"
    return bind_config(config, rig_id, fingerprint(driver_path), camera_path)


def bind_config(config, rig_id, driver_sha256, camera_path):
    lower, upper, _ = calibrated_limits(config)
    for name, angle, low, high in zip(JOINTS, PREPARED_RAD, lower, upper):
        if not low <= angle <= high:
            raise ValueError(f"{name} ready pose has no target within the configured driver limits")

    config["calibrated"] = True
    config["commissioning"] = {
        "rig_id": rig_id,
        "policy_sha256": POLICY_SHA256,
        "driver_config_sha256": driver_sha256,
        "camera_config_sha256": camera_fingerprint(camera_path),
    }
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+", help="Independent static fit captures")
    parser.add_argument("--holdout", type=Path, nargs="+", help="Separate static validation captures")
    parser.add_argument("--tolerance-rad", type=float, help="Predeclared maximum absolute fit error")
    parser.add_argument("--verified-identity", action="store_true",
                        help="Register the operator-confirmed identity mapping from ROS to motion_001")
    parser.add_argument("--rig-id", help="Verified arm and mounting ID for --verified-identity")
    parser.add_argument("--driver-config", type=Path, required=True, help="Exact installed joints.yaml")
    parser.add_argument("--camera-config", type=Path, required=True, help="Registered robot.json")
    parser.add_argument("--output", type=Path, required=True, help="New real-arm robot config. Refuses to overwrite.")
    args = parser.parse_args()
    fit_options = (args.train, args.holdout, args.tolerance_rad)
    if args.verified_identity:
        if not args.rig_id or any(value is not None for value in fit_options):
            parser.error("--verified-identity requires --rig-id and takes no pose-fitting options")
    elif args.rig_id or any(value is None for value in fit_options):
        parser.error("Supply --train, --holdout and --tolerance-rad, or use --verified-identity with --rig-id")
    try:
        driver_sha256 = fingerprint(args.driver_config)
        limits = driver_limits(args.driver_config)
        if args.verified_identity:
            config = verified_identity(args.rig_id, args.driver_config, args.camera_config, limits)
        else:
            config = commission([read_pose(path) for path in args.train],
                                [read_pose(path) for path in args.holdout],
                                args.tolerance_rad, args.driver_config, args.camera_config, limits)
        if (config["commissioning"]["driver_config_sha256"] != driver_sha256
                or fingerprint(args.driver_config) != driver_sha256):
            raise ValueError("Driver configuration changed during registration")
        payload = json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    except (OSError, ValueError, KeyError, TypeError, BadZipFile, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Commissioning failed: {error}\n")
    print(f"Saved verified joint map to {args.output}")


if __name__ == "__main__":
    main()
