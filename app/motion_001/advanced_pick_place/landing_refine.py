"""Fit contextual touchdown targets from physical trajectories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean, median

import numpy as np

from .ee_policy import DISTAL, DURATION, EEPolicy, NORMAL, load_ee_policy
from .env import AdvancedEnv
from .motion_metrics import DEVELOPMENT_SEEDS, run_episode
from .observation import OBSERVATION_GROUPS


CALIBRATION = tuple(range(53000, 53012))
TRAINING = tuple(range(53100, 53108))
# Carry interpolation, empirical XY gain, projected pitch gain.
PROPOSALS = (
    (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.8, 0.30, 0.0),
    (1.0, 0.55, 0.30), (1.0, 0.70, 0.0), (1.0, 0.0, 0.60),
    (0.9, 0.4, 0.55), (0.65, 0.5, -0.35),
)
PLACEMENT_PROPOSALS = (
    (0.0, 0.45, 0.0, -0.0007, 0.35),
    (0.35, 0.45, 0.0, -0.0010, 0.42),
    (0.65, 0.45, 0.0, -0.0010, 0.42),
    (0.80, 0.45, 0.0, -0.0013, 0.48),
    (1.0, 0.45, 0.0, -0.0015, 0.55),
    (0.65, 0.45, 0.18, -0.0014, 0.60),
)
PAYLOAD = PARENT = None
ENVS = {}
OBSERVATION_SLICES = {}
offset = 0
for name, width in OBSERVATION_GROUPS:
    OBSERVATION_SLICES[name] = slice(offset, offset + width)
    offset += width


def observation_rotation(observation, key):
    first, second = observation[OBSERVATION_SLICES[key]].reshape(2, 3)
    return rotation(first, second)


def initialize(parent, training=None):
    global PARENT, PAYLOAD, ENVS
    PARENT = load_ee_policy(parent)
    PAYLOAD = None if training is None else np.asarray(training, dtype=float)
    ENVS = {}


def environment(profile):
    mode = "policy" if profile else "hold"
    if mode not in ENVS:
        ENVS[mode] = AdvancedEnv(servo_mode=mode)
    return ENVS[mode]


def rotation(first, second):
    return np.column_stack((first, second, np.cross(first, second)))


def normalize(vector):
    return vector / max(np.linalg.norm(vector), 1e-8)


class ProbeActor(EEPolicy):
    """Record physical grasp orientation at the parent's first seat command."""

    def predict(self, obs):
        command = super().predict(obs)
        if self.last_segment == 5 and self.measurement is None:
            control = self.last_control_info
            projected_x = np.asarray(control["ee_projected_jaw_axis"])
            projected_z = -np.asarray(control["ee_projected_approach_axis"])
            seat = rotation(projected_x, np.cross(projected_z, projected_x))
            hand = observation_rotation(obs, "grasp_axes_base")
            cube = observation_rotation(obs, "cube_rotation_axes_base")
            held = seat @ hand.T @ cube
            axis_index = int(np.argmax(np.abs(held[2])))
            up = held[:, axis_index] * np.sign(held[2, axis_index])
            vertical = np.array([0.0, 0.0, 1.0])
            # Rotation around the fixed jaw axis leaves jaw opposition intact.
            p = normalize(up - projected_x * (projected_x @ up))
            q = normalize(vertical - projected_x * (projected_x @ vertical))
            pitch = np.arctan2(projected_x @ np.cross(p, q), p @ q)
            self.measurement = float(np.clip(pitch, -0.25, 0.25))
        return command


def probe(seed):
    env = environment(0.0)
    actor = ProbeActor(PARENT.contexts, PARENT.trajectories, PARENT.pose_frames,
                       PARENT.offsets, PARENT.bandwidth, env)
    actor.measurement = None
    row = run_episode(env, actor, seed)
    delta = np.clip(env.goal_xy - env.last_sample["cube_pos"][:2], -0.008, 0.008)
    row["calibration_measurement"] = [
        row["initial_x_m"], row["initial_y_m"], row["initial_yaw_rad"],
        *(delta if row["release_s"] is not None or row["setdown_s"] is not None else [0.0, 0.0]),
        actor.measurement if actor.measurement is not None else 0.0,
    ]
    return row


def landing_actor(parent, parameters, calibration, env=None):
    values = np.asarray(parameters, dtype=float)
    if len(values) == 3:
        values = np.r_[values, 0.0, 0.0]
    profile, xy_gain, pitch_gain, height, dwell = values
    samples = parent.trajectories.copy()
    relative = parent.contexts[:, None, :] - calibration[None, :, :3]
    relative[:, :, 2] = np.angle(np.exp(4j * relative[:, :, 2])) / 4
    squared = np.sum((relative / [0.022, 0.040, 0.38]) ** 2, axis=-1)
    weights = np.exp(-0.5 * squared)
    bias = weights @ calibration[:, 3:] / (2.5 + weights.sum(axis=1, keepdims=True))
    for landmark, fraction in ((5, 1.0), (6, 0.92)):
        samples[:, landmark, :2] += xy_gain * fraction * bias[:, :2]
    samples[:, 5, 2] += height
    samples[:, 5, DURATION] += dwell
    normal = samples[:, 5, NORMAL]
    normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    distal = samples[:, 5, DISTAL].copy()
    angle = (pitch_gain * bias[:, 2])[:, None]
    samples[:, 5, DISTAL] = (
        np.cos(angle) * distal + np.sin(angle) * np.cross(normal, distal)
        + (1 - np.cos(angle)) * np.sum(normal * distal, axis=1, keepdims=True) * normal
    )
    servo = np.zeros(len(parent.pose_frames))
    servo[4] = profile
    return EEPolicy(parent.contexts, samples, parent.pose_frames, parent.offsets,
                    parent.bandwidth, env, servo_profile=servo if profile else None)


def trial(job):
    parameters, seed = job
    actor = landing_actor(PARENT, parameters, PAYLOAD, environment(parameters[0]))
    return run_episode(actor.env, actor, seed)


def metrics(rows):
    success = [row for row in rows if row["success"]]
    tilt = [row["touchdown_tilt_deg"] for row in success if row["touchdown_tilt_deg"] is not None]
    center = [row["final_xy_error_mm"] for row in success]
    jitter = [row["carry_ee_rms_mm"] for row in rows if row["carry_ee_rms_mm"] is not None]
    average_return = mean(row["total_reward"] for row in rows)
    return {
        "successes": len(success), "count": len(rows),
        "mean_return": average_return,
        "center_error_mm_mean": mean(center) if center else None,
        "tilt_deg_mean": mean(tilt) if tilt else None,
        "carry_jitter_mm_median": median(jitter) if jitter else None,
        "score": average_return - 0.25 * mean(center or [12.5]) - 0.10 * mean(tilt or [20])
        - 0.12 * median(jitter or [5]),
    }


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--placement-only", action="store_true")
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True)
    source = out / "source"
    source.mkdir()
    parent = out / "stage1_input.npz"
    shutil.copy2(args.parent, parent)
    files = ("landing_refine.py", "ee_policy.py", "env.py", "motion_metrics.py",
             "control.py", "observation.py", "reward.py", "success.py")
    for name in files:
        shutil.copy2(Path(__file__).with_name(name), source / name)
    proposals = PLACEMENT_PROPOSALS if args.placement_only else PROPOSALS
    seeds = (53103, 53105, *range(53200, 53206)) if args.placement_only else TRAINING
    write(out / "config.json", {
        "stage1_sha256": digest(parent), "calibration_seeds": CALIBRATION, "training_seeds": seeds,
        "development_seeds": DEVELOPMENT_SEEDS, "proposals": proposals,
        "calibration_source": str(args.calibration) if args.calibration else None,
        "source_sha256": {name: digest(source / name) for name in files},
    })
    if args.calibration:
        calibrated = json.loads(args.calibration.read_text(encoding="utf-8"))
        if tuple(row["seed"] for row in calibrated) != CALIBRATION:
            raise ValueError("Calibration evidence must use the prescribed independent seeds")
    else:
        with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(parent,)) as pool:
            calibrated = list(pool.map(probe, CALIBRATION))
    write(out / "calibration.json", calibrated)
    calibration = [entry["calibration_measurement"] for entry in calibrated]
    print("Calibrated", len(calibration), "held-pose observations", flush=True)
    with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(parent, calibration)) as pool:
        records = []
        with (out / "training.jsonl").open("x", encoding="utf-8") as stream:
            for index, parameters in enumerate(proposals):
                rows = list(pool.map(trial, [(parameters, seed) for seed in seeds]))
                entry = {"option": index, "parameters": parameters, **metrics(rows), "rows": rows}
                records.append(entry)
                print(json.dumps(entry), file=stream, flush=True)
                print("Train", index, entry["successes"], entry["score"], flush=True)
        selected = max(records, key=lambda entry: (entry["successes"], entry["score"]))
        parameters = selected["parameters"]
        actor = landing_actor(load_ee_policy(parent), parameters, np.asarray(calibration))
        actor.save(out / "policy.npz")
        write(out / "servo.json", {"mode": "policy"} if parameters[0] else {"mode": "hold"})
        # Read back the standard EE archive in a new pool before development.
    with ProcessPoolExecutor(args.jobs) as pool:
        from .motion_metrics import _worker

        mode = "policy" if parameters[0] else "hold"
        rows = list(pool.map(_worker, [(out / "policy.npz", mode, 0.0, seed) for seed in DEVELOPMENT_SEEDS]))
    write(out / "development.json", {
        **metrics(rows), "rows": rows, "selected": parameters,
        "policy_sha256": digest(out / "policy.npz"), "training": selected,
    })
    print("Development", metrics(rows), flush=True)


if __name__ == "__main__":
    main()
