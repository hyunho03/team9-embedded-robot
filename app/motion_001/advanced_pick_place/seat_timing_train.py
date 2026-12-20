"""Learn seating time and feasible held-pose orientation inside an EE actor."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean, median

import mujoco
import numpy as np

from .ee_policy import DISTAL, DURATION, EEPolicy, NORMAL, POSITION, RATE, load_ee_policy
from .env import AdvancedEnv
from .evaluate import Episode
from .motion_metrics import DEVELOPMENT_SEEDS, _worker, run_episode


CALIBRATION = tuple((seed, None) for seed in range(56500, 56510)) + (
    (56510, (0.275, 0.052, np.deg2rad(43.0))),
    (56511, (0.305, -0.050, np.deg2rad(-47.0))),
)
SCREEN = tuple((seed, None) for seed in range(56600, 56608)) + (
    (56608, (0.270, -0.060, np.deg2rad(44.0))),
    (56609, (0.330, 0.060, np.deg2rad(-44.0))),
    (56610, (0.285, -0.060, np.deg2rad(-46.0))),
    (56611, (0.325, 0.060, np.deg2rad(46.0))),
)
# Constant timing addition, contextual timing gain, projected orientation gain.
PROPOSALS = ((0., 0., 0.), (.75, 0., 0.), (.18, 1., 0.),
             (.18, 1., .65), (.28, .80, 1.25))
PATIENT = 1.20
SEAT = 6
PARENT = ENV = COEFFICIENTS = None


def initialize(parent, coefficients=None):
    global PARENT, ENV, COEFFICIENTS
    PARENT = load_ee_policy(parent)
    ENV = AdvancedEnv(servo_mode="policy")
    COEFFICIENTS = coefficients


def contextual_features(poses):
    x, y, yaw = np.asarray(poses).T
    x = (x - 0.30) / 0.03
    y = y / 0.06
    return np.column_stack((np.ones_like(x), x, y, np.sin(4*yaw), np.cos(4*yaw), np.abs(y)))


def actor_with_changes(parent, settings, coefficients):
    constant, timing, orientation = settings
    samples = parent.trajectories.copy()
    if coefficients is None:
        corrections = np.zeros((len(samples), 7))
    else:
        corrections = contextual_features(parent.contexts) @ coefficients
    samples[:, SEAT, DURATION] += constant + timing * np.clip(corrections[:, 0], 0., .9)
    for landmark, blend in ((5, .85), (SEAT, 1.0), (7, .85)):
        samples[:, landmark, NORMAL] += blend * orientation * np.clip(corrections[:, 1:4], -.22, .22)
        samples[:, landmark, DISTAL] += blend * orientation * np.clip(corrections[:, 4:7], -.22, .22)
    return EEPolicy(parent.contexts, samples, parent.pose_frames, parent.offsets, parent.bandwidth,
                    servo_profile=parent.servo_profile)


def reachable_orientation(kinematics, target, seed):
    """Prefer XYZ reach at given pose while penalizing tool orientation changes."""
    joints = np.clip(seed.copy(), *kinematics.limits)
    target_xyz = target[POSITION]
    target_x, target_approach = target[NORMAL], target[DISTAL]
    best = (np.inf, target_x, target_approach)
    for _ in range(45):
        xyz, normal, approach = kinematics.forward(joints)
        error = np.r_[target_xyz - xyz, .013 * (target_x - normal), .010 * (target_approach - approach)]
        loss = float(error @ error)
        if loss < best[0]:
            best = (loss, normal.copy(), approach.copy())
        mujoco.mj_jacSite(kinematics.model, kinematics.data, kinematics.jac_pos, kinematics.jac_rot,
                          kinematics.site)
        angular = (kinematics.base @ kinematics.jac_rot[:, kinematics.dofs]).T
        jacobian = np.vstack((kinematics.base @ kinematics.jac_pos[:, kinematics.dofs],
                              .013 * np.cross(angular, normal).T, .010 * np.cross(angular, approach).T))
        delta = np.linalg.solve(jacobian.T @ jacobian + 2.5e-6 * np.eye(5), jacobian.T @ error)
        update = np.clip(joints + np.clip(delta, -.16, .16), *kinematics.limits)
        if np.max(np.abs(update - joints)) < 1e-6:
            break
        joints = update
    return np.r_[best[1] - target_x, best[2] - target_approach]


def measure(case):
    seed, pose = case
    actor = actor_with_changes(PARENT, (PATIENT, 0., 0.), None).bind(ENV)
    reset = ENV.reset
    if pose is not None:
        ENV.reset = lambda *, seed: reset(seed=seed, options={"cube_pose": pose})
    try:
        episode = Episode(ENV, actor, seed)
    finally:
        if pose is not None:
            del ENV.reset
    entered = stable_since = settled = travel = projection = residual = extra = None
    while not episode.done:
        previous_joints = ENV.joint_positions.copy()
        previous_command = ENV.control_targets.copy()
        now = episode.time
        episode.step()
        if actor.last_segment != SEAT:
            continue
        if entered is None:
            entered = now
            target = np.asarray(actor.last_control_info["ee_policy_output"])
            projection = reachable_orientation(actor.kinematics, target, previous_joints[:5])
            residual = actor.last_control_info["ee_position_error_m"]
            low, high = ENV.joint_ranges[:5].T
            joint_goal = low + .5 * (actor.command[:5] + 1) * (high - low)
            travel = ENV.control_dt * np.max(np.abs(joint_goal - previous_command[:5]) / ENV.action_scale[:5])
            travel /= max(.05, target[RATE])
            extra = max(0., travel - (target[DURATION] - PATIENT))
        sample = ENV.last_sample
        info = episode.info
        if sample["floor_contact"] and info["grasp_valid"] and info["footprint_inside"]:
            if stable_since is None:
                stable_since = episode.time
            if settled is None and episode.time - stable_since >= .095:
                settled = episode.time
        else:
            stable_since = None
    outcome = episode.outcome()
    if entered is None:
        return {"seed": seed, "usable": False, "success": outcome["success"]}
    nominal = float(actor.targets[SEAT, DURATION] - PATIENT)
    observed = (settled - entered) if settled is not None else None
    duration = max(0., nominal, (observed or nominal) + .12, float(travel))
    return {"seed": seed, "usable": True, "success": outcome["success"], "pose": episode.initial_pose,
            "seat_start_s": entered, "stable_supported_s": settled, "nominal_seat_duration_s": nominal,
            "servo_travel_s": float(travel), "ik_residual_m": residual, "extra_travel_s": float(extra),
            "target_latency_s": float(np.clip(duration - nominal, 0., .9)),
            "orientation_delta": projection.tolist()}


def compare(job):
    settings, seed, pose = job
    actor = actor_with_changes(PARENT, settings, COEFFICIENTS).bind(ENV)
    return run_episode(ENV, actor, seed, pose=pose)


def metrics(rows):
    placed = [row for row in rows if row["success"]]
    center = [row["final_xy_error_mm"] for row in placed]
    tilt = [row["touchdown_tilt_deg"] for row in placed if row["touchdown_tilt_deg"] is not None]
    time = [row["elapsed_s"] for row in placed]
    carry = [row["carry_ee_rms_mm"] for row in rows if row["carry_ee_rms_mm"] is not None]
    returns = mean(row["total_reward"] for row in rows)
    return {"successes": len(placed), "count": len(rows), "mean_return": returns,
            "mean_success_xy_mm": mean(center) if center else None,
            "mean_success_tilt_deg": mean(tilt) if tilt else None,
            "mean_success_elapsed_s": mean(time) if time else None,
            "median_carry_rms_mm": median(carry) if carry else None,
            "score": returns - .17 * mean(center or [12.5]) - .08 * mean(tilt or [20])}


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True)
    source = out / "source"
    source.mkdir()
    for name in ("seat_timing_train.py", "ee_policy.py", "env.py", "evaluate.py", "control.py",
                 "observation.py", "reward.py", "success.py", "motion_metrics.py"):
        shutil.copy2(Path(__file__).with_name(name), source / name)
    parent = out / "parent.npz"
    shutil.copy2(args.parent, parent)
    if load_ee_policy(parent).trajectories.shape[1] != 9:
        raise ValueError("Expected held-hover, seating, opening and withdrawal landmarks")
    write(out / "configuration.json", {
        "parent_sha256": digest(parent), "calibration_seeds": CALIBRATION, "training_cases": SCREEN,
        "development_seeds": DEVELOPMENT_SEEDS, "proposals": PROPOSALS,
        "source_hashes": {path.name: digest(path) for path in source.iterdir()},
    })
    with ProcessPoolExecutor(2, initializer=initialize, initargs=(parent,)) as pool:
        calibration = list(pool.map(measure, CALIBRATION))
    write(out / "calibration.json", calibration)
    usable = [datum for datum in calibration if datum["usable"]]
    design = contextual_features([datum["pose"] for datum in usable])
    targets = np.array([[datum["target_latency_s"], *datum["orientation_delta"]] for datum in usable])
    ridge = np.diag([.30, 3., 3., 3., 3., 3.])
    coefficients = np.linalg.solve(design.T @ design + ridge, design.T @ targets)
    write(out / "learned_coefficients.json", coefficients.tolist())
    print("Calibration", len(usable), "mean extra dwell", mean(targets[:, 0]), flush=True)
    scored = []
    with ProcessPoolExecutor(2, initializer=initialize, initargs=(parent, coefficients)) as pool:
        with (out / "training.jsonl").open("x", encoding="utf-8") as stream:
            for index, settings in enumerate(PROPOSALS):
                rows = list(pool.map(compare, [(settings, seed, pose) for seed, pose in SCREEN]))
                entry = {"option": index, "parameters": settings, **metrics(rows), "rows": rows}
                scored.append(entry)
                print(json.dumps(entry), file=stream, flush=True)
                print("Training", index, entry["successes"], entry["score"], flush=True)
    selected = max(scored, key=lambda row: (row["successes"], row["score"]))
    artifact = out / "policy.npz"
    actor_with_changes(load_ee_policy(parent), selected["parameters"], coefficients).save(artifact)
    write(out / "servo.json", {"mode": "policy"})
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(_worker, [(artifact, "policy", 0., seed) for seed in DEVELOPMENT_SEEDS]))
    result = {**metrics(rows), "training_selection": selected, "rows": rows, "policy_sha256": digest(artifact)}
    write(out / "development.json", result)
    print("Development", metrics(rows), flush=True)


if __name__ == "__main__":
    main()
