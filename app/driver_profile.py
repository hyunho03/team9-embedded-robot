"""Create and compare JetsonCube driver profiles without commanding the arm."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

from robot_io import JOINTS, RobotIO, _numbers


ROOT = Path(__file__).resolve().parents[1]
WEEK6_SPEEDS = dict(zip(JOINTS, (1.0, 1.0, 1.0, 1.5, 2.0, 2.0)))
WEEK6_CONTROL_HZ = 100.0
WEEK6_PUBLISH_HZ = 50.0


def read_yaml(path):
    import yaml

    try:
        value = yaml.safe_load(path.read_bytes())
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid driver YAML: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def speed_limits(settings):
    speeds = settings["max_vel_rad_s"]
    if not isinstance(speeds, dict) or set(speeds) != set(JOINTS):
        raise ValueError("Driver speed limits must contain exactly the six named joints")
    values = _numbers([speeds[name] for name in JOINTS], len(JOINTS), "Driver speeds")
    if min(values) <= 0:
        raise ValueError("Driver speeds must be positive")
    return dict(zip(JOINTS, values))


def rate(settings, name):
    value, = _numbers([settings[name]], 1, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def validate_config_pair(driver_yaml, speeds_json):
    """Compare the limits used by the actual driver and the policy screen."""
    settings = read_yaml(Path(driver_yaml))
    speeds = json.loads(Path(speeds_json).read_text(encoding="utf-8"))
    if settings["joint_names"] != list(JOINTS):
        raise ValueError("Driver joint names and order do not match the commissioned arm")
    limits = speed_limits(settings)
    control_hz = rate(settings, "control_hz")
    publish_hz = rate(settings, "publish_hz")
    if limits != speed_limits(speeds) or control_hz != rate(speeds, "control_hz"):
        raise ValueError("Driver YAML and speed JSON disagree on joint limits or control_hz")
    profile = speeds.get("profile", "baseline")
    if profile not in ("baseline", "week6"):
        raise ValueError(f"Unsupported driver profile: {profile}")
    if profile == "week6" and (limits != WEEK6_SPEEDS or control_hz != WEEK6_CONTROL_HZ
                               or publish_hz != WEEK6_PUBLISH_HZ):
        raise ValueError("The week6 profile does not match the declared trial configuration")
    return {
        "profile": profile, "max_vel_rad_s": limits,
        "control_hz": control_hz, "publish_hz": publish_hz,
        "sha256": hashlib.sha256(Path(driver_yaml).read_bytes()).hexdigest(),
    }


def create_week6(source, output, policy_python):
    """Produce a new, commissioned config directory from the unchanged baseline."""
    import yaml

    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    driver = source / "driver.joints.yaml"
    camera = source / "camera.json"
    baseline = validate_config_pair(driver, source / "driver-speeds.json")
    if baseline["profile"] != "baseline":
        raise ValueError("Create the week6 profile from the baseline config")
    original = json.loads((source / "robot.v1.json").read_text(encoding="utf-8"))
    bound = original["commissioning"]
    if original["calibrated"] is not True or (
        bound["driver_config_sha256"] != baseline["sha256"]
        or bound["camera_config_sha256"] != hashlib.sha256(camera.read_bytes()).hexdigest()
    ):
        raise ValueError("Baseline driver or camera differs from the calibrated configuration")
    if any(row["sign"] != 1 or row["offset_rad"] != 0 for row in original["joints"].values()):
        raise ValueError("Automatic re-registration requires the confirmed identity map")

    candidate = read_yaml(driver)
    candidate.update(max_vel_rad_s=WEEK6_SPEEDS, control_hz=WEEK6_CONTROL_HZ, publish_hz=WEEK6_PUBLISH_HZ)
    speed_settings = {
        "profile": "week6", "source": "Week 6 course trial profile",
        "max_vel_rad_s": WEEK6_SPEEDS, "control_hz": WEEK6_CONTROL_HZ,
    }
    with tempfile.TemporaryDirectory(prefix=".profile-", dir=output.parent) as temporary:
        staged = Path(temporary) / "config"
        staged.mkdir()
        new_driver = staged / driver.name
        new_camera = staged / camera.name
        new_robot = staged / "robot.v1.json"
        new_driver.write_text(yaml.safe_dump(candidate, sort_keys=False), encoding="utf-8")
        new_camera.write_bytes(camera.read_bytes())
        new_speeds = staged / "driver-speeds.json"
        new_speeds.write_text(json.dumps(speed_settings, indent=2) + "\n", encoding="utf-8")
        applied = validate_config_pair(new_driver, new_speeds)
        command = [
            str(policy_python), "-B", str(ROOT / "app" / "commission.py"),
            "--verified-identity", "--rig-id", bound["rig_id"], "--driver-config", str(new_driver),
            "--camera-config", str(new_camera), "--output", str(new_robot),
        ]
        subprocess.run(command, check=True, timeout=45, stdout=sys.stderr)
        registered = json.loads(new_robot.read_text(encoding="utf-8"))
        expected = {**original, "commissioning": {**bound, "driver_config_sha256": applied["sha256"]}}
        if registered != expected:
            raise ValueError("Re-registration changed the existing joint mapping or other protection settings")
        if output.exists():
            raise FileExistsError(f"Output path appeared during profile generation: {output}")
        staged.rename(output)
    return {**applied, "config_dir": str(output), "preparation_speed_fraction": .06}


def measure_feedback(robot, seconds):
    """Read timestamps without enabling torque or creating a target publisher."""
    if not 1 <= seconds <= 20:
        raise ValueError("Feedback sample window must be between 1 and 20 seconds")
    robot.read(timeout=2)
    until = time.monotonic() + seconds
    stamps = []
    while time.monotonic() < until:
        robot.read(timeout=min(.10, max(0., until - time.monotonic())))
        stamp = robot.feedback_stamp()
        if stamp is not None and (not stamps or stamp > stamps[-1]):
            stamps.append(stamp)
        time.sleep(.001)
    gaps = [(later - earlier) * 1e-9 for earlier, later in zip(stamps, stamps[1:])]
    if not gaps:
        raise RuntimeError("No repeated fresh joint feedback samples")
    return {
        "sample_count": len(stamps),
        "median_interval_s": statistics.median(gaps),
        "maximum_interval_s": max(gaps),
        "observed_publish_hz": len(gaps) / sum(gaps),
        "last_joints_rad": robot.read(timeout=.05),
    }


def main():
    commands = argparse.ArgumentParser(description=__doc__)
    sub = commands.add_subparsers(dest="command", required=True)
    for name in ("status", "week6", "feedback"):
        command = sub.add_parser(name)
        command.add_argument("--config-dir", type=Path, default=ROOT / "config")
        if name == "week6":
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--policy-python", type=Path, default=ROOT / ".runtime/policy/bin/python")
        elif name == "feedback":
            command.add_argument("--seconds", type=float, default=3.)
        elif name == "status":
            command.add_argument("--wait-for-driver", action="store_true",
                                 help="Allow up to 5s for ROS discovery during capture-start")
    args = commands.parse_args()
    try:
        if args.command == "week6":
            result = create_week6(args.config_dir, args.output, args.policy_python)
        else:
            driver = args.config_dir / "driver.joints.yaml"
            expected = validate_config_pair(driver, args.config_dir / "driver-speeds.json")
            with RobotIO(args.config_dir / "robot.v1.json") as robot:
                if args.command == "status" and args.wait_for_driver:
                    from direct_run import wait_for_driver_graph
                    wait_for_driver_graph(robot)
                robot.read(timeout=3)
                running = robot.verify_driver_profile()
                for key in ("sha256", "control_hz", "publish_hz", "max_vel_rad_s"):
                    if running[key] != expected[key]:
                        raise RuntimeError(f"Running driver differs from the configured {key}")
                if str(driver.resolve()) != running.get("config_path"):
                    raise RuntimeError("Restart the driver from the selected installation")
                result = {"expected": expected, "running": running}
                if args.command == "feedback":
                    result["feedback"] = measure_feedback(robot, args.seconds)
    except (OSError, ValueError, TypeError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
        commands.exit(1, f"Driver profile: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
