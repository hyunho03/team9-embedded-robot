"""Validate and execute the rig's measured route to the policy's start pose."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

from robot_io import JOINTS, PREPARED_RAD, _numbers


def load_route(path, robot_config, driver_speeds):
    route = json.loads(path.read_text(encoding="utf-8"))
    for label, config in (("robot_config", robot_config), ("driver_speeds", driver_speeds)):
        if route[f"{label}_sha256"] != hashlib.sha256(config.read_bytes()).hexdigest():
            raise ValueError(f"Preparation route does not match {label}")
    reference = route.get("verification_reference")
    if route.get("verified_on_rig") is not True or not isinstance(reference, str) or not reference.strip():
        raise ValueError("Preparation requires a documented route checked on this rig")
    start = _numbers(route["start_rad"], len(JOINTS), "start_rad")
    waypoints = route["waypoints_rad"]
    if not isinstance(waypoints, list) or not 1 <= len(waypoints) <= 16:
        raise ValueError("Preparation needs one to sixteen checked waypoints")
    waypoints = [_numbers(q, len(JOINTS), "waypoint") for q in waypoints]
    if waypoints[-1] != PREPARED_RAD:
        raise ValueError("Last preparation waypoint must be the frozen ready pose")
    tolerance, fraction, duration = _numbers(
        [route["start_tolerance_rad"], route["speed_fraction"], route["max_duration_s"]],
        3, "Preparation tolerances",
    )
    if not (0 < tolerance <= .04 and 0 < fraction <= .5 and 0 < duration <= 30):
        raise ValueError("Preparation start tolerance, speed fraction or duration is outside its bounds")
    speed_config = json.loads(driver_speeds.read_text(encoding="utf-8"))
    speeds = _numbers([speed_config["max_vel_rad_s"][name] for name in JOINTS], 6, "Driver speeds")
    hz = _numbers([speed_config["control_hz"]], 1, "Driver update rate")[0]
    if min(speeds) <= 0 or hz <= 0:
        raise ValueError("Driver speeds and rate must be positive")
    return start, waypoints, tolerance, tuple(speed * fraction for speed in speeds), duration, hz


def validate_start(actual, nominal, tolerance):
    if any(abs(a - n) > tolerance for a, n in zip(actual, nominal)):
        raise RuntimeError("Current joints are outside the checked preparation start neighborhood")


def minimum_nominal_move_s(start, waypoints, speeds):
    """Estimate planned interpolation time before settling and telemetry delays."""
    points = [start, *waypoints]
    return sum(max(abs(goal - q) / speed for goal, q, speed in zip(target, before, speeds))
               for before, target in zip(points, points[1:]))


def check_model_route(config, actual, waypoints):
    import mujoco
    import numpy as np

    from check_driver import calibrated_limits
    sys.path.insert(0, str(Path(__file__).resolve().parent / "motion_001"))
    from advanced_pick_place.env import AdvancedEnv

    env = AdvancedEnv()
    try:
        env.reset(seed=0)
        model, data = env.model, env.data
        lower, upper, _ = calibrated_limits(config)
        lower = np.maximum(lower, env.joint_ranges[:, 0])
        upper = np.minimum(upper, env.joint_ranges[:, 1])
        route = np.asarray([actual, *waypoints], dtype=float)
        if not np.isfinite(route).all() or np.any(route < lower) or np.any(route > upper):
            raise ValueError("Preparation route contains joints outside calibrated and model limits")
        floor = data.geom_xpos[env._floor_geom_id, 2] + model.geom_size[env._floor_geom_id, 2]
        jaws = []
        for geom in env._fixed_geoms | env._moving_geoms:
            mesh = model.geom_dataid[geom]
            first = model.mesh_vertadr[mesh]
            jaws.append((geom, model.mesh_vert[first:first + model.mesh_vertnum[mesh]]))
        for index, (before, target) in enumerate(zip(route[:-1], route[1:]), 1):
            samples = max(2, math.ceil(np.max(np.abs(target - before)) / .005) + 1)
            for q in np.linspace(before, target, samples):
                data.qpos[env.joint_qpos_addresses] = q
                mujoco.mj_forward(model, data)
                lowest = min((vertices @ data.geom_xmat[geom].reshape(3, 3)[2]).min()
                             + data.geom_xpos[geom, 2] for geom, vertices in jaws)
                if lowest < floor + .005 or env.measure()["unsafe_collision"]:
                    raise ValueError(f"Preparation waypoint {index}: simulated collision or <5 mm jaw clearance")
    finally:
        env.close()


def move_to_ready(robot, actual, waypoints, speeds, hz, deadline, record):
    period = max(.05, 1 / hz)
    record("prepare_start", joints_rad=actual)
    previous_waypoint = actual
    for index, target in enumerate(waypoints, 1):
        start = list(robot.read())
        record("prepare_feedback", waypoint=index, joints_rad=start)
        robot.validate_target(start)
        tolerance = min(robot.home_tolerance, .025)
        validate_start(start, previous_waypoint, .005 if index == 1 else tolerance)
        now = time.monotonic()
        travel = max(abs(goal - q) / speed for goal, q, speed in zip(target, start, speeds))
        count = max(1, math.ceil(travel / period))
        previous_time = now
        for step in range(1, count + 1):
            due = previous_time + period
            if due >= deadline:
                raise TimeoutError("Preparation deadline reached before ready pose")
            time.sleep(max(0, due - time.monotonic()))
            if time.monotonic() >= deadline:
                raise TimeoutError("Preparation deadline reached before ready pose")
            command = [q + (goal - q) * step / count for q, goal in zip(start, target)]
            try:
                robot.send(command)
            except (Exception, KeyboardInterrupt):
                record("prepare_command_interrupted", waypoint=index, command_rad=command)
                raise
            record("prepare_command", waypoint=index, command_rad=command)
            previous_time = time.monotonic()
        # Wait until the feedback reaches each corner before turning toward the next one.
        settled = 0
        while settled < 3:
            if deadline - time.monotonic() <= period:
                raise TimeoutError(f"Preparation waypoint {index} did not settle")
            time.sleep(period)
            measured = robot.read(timeout=0)
            record("prepare_feedback", waypoint=index, joints_rad=measured)
            near_waypoint = all(abs(q - goal) <= tolerance for q, goal in zip(measured, target))
            settled = settled + 1 if near_waypoint else 0
        record("prepare_waypoint", waypoint=index, joints_rad=measured)
        previous_waypoint = target
    record("prepare_finished", joints_rad=measured)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.robot_config.read_text(encoding="utf-8"))
    request = json.loads(args.request.read_text(encoding="utf-8"))
    check_model_route(config, request["start_rad"], request["waypoints_rad"])
