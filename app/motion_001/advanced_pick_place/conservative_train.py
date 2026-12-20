"""Fit conservative carry interpolation and landing corrections in MuJoCo."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean, median
import time

import numpy as np

from .ee_policy import DISTAL, DURATION, JAW, NORMAL, RATE, EEPolicy, load_ee_policy
from .env import AdvancedEnv
from .motion_metrics import DEVELOPMENT_SEEDS, run_episode
from .policy import load_actor


TRAINING = tuple(range(54000, 54008))
FIELDS = ("carry_profile", "carry_rate_delta", "seat_height_mm", "seat_pitch_deg",
          "seat_rate_delta", "seat_dwell_s", "seat_jaw_delta", "seat_x_mm")
PROPOSALS = (
    (0.00, 0.000, 0., 0., 0., 0., 0., 0.),
    (0.20, 0.000, 0., 0., 0., 0., 0., 0.),
    (0.35, 0.000, 0., 0., 0., 0., 0., 0.),
    (0.48, 0.000, 0., 0., 0., 0., 0., 0.),
    (0.60, 0.000, 0., 0., 0., 0., 0., 0.),
    (0.35, -0.022, 0.35, 0., -0.022, .15, 0., .5),
    (0.48, -0.022, 0.35, -1.5, -0.028, .17, .002, .5),
    (0.48, -0.022, -0.35, 1.5, -0.024, .17, 0., .5),
    (0.60, -0.035, 0.35, 0., -0.018, .20, .0025, 0.),
)
PARENT = ENV = None


def actor_from_gains(parent, parameters, env=None):
    """Save learned direct targets and carry profile in the standard archive."""
    fraction, speed, height, pitch, seat_rate, dwell, grip, center_x = parameters
    points = parent.trajectories.copy()
    offsets = parent.offsets.copy()
    offsets[4, RATE] += speed
    offsets[5, 2] += 0.001 * height
    offsets[5:7, 0] += 0.001 * center_x
    offsets[5, RATE] += seat_rate
    offsets[5, DURATION] += dwell
    offsets[5, JAW] += grip
    if pitch:
        normal = points[:, 5, NORMAL]
        normal = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
        distal = points[:, 5, DISTAL].copy()
        angle = np.deg2rad(pitch)
        points[:, 5, DISTAL] = (
            np.cos(angle) * distal + np.sin(angle) * np.cross(normal, distal)
            + (1 - np.cos(angle)) * normal * np.sum(normal * distal, axis=-1, keepdims=True)
        )
    profile = np.zeros(len(parent.pose_frames))
    profile[4] = fraction
    return EEPolicy(parent.contexts, points, parent.pose_frames, offsets, parent.bandwidth, env,
                    servo_profile=profile)


def setup(path):
    global PARENT, ENV
    PARENT = load_ee_policy(path)
    ENV = AdvancedEnv(servo_mode="policy")


def rollout(job):
    parameters, seed = job
    return run_episode(ENV, actor_from_gains(PARENT, parameters, ENV), seed)


def reloaded(job):
    path, seed = job
    return run_episode(ENV, load_actor(path, ENV), seed)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(rows):
    successes = [row for row in rows if row["success"]]
    vibration = [row["carry_ee_rms_mm"] for row in rows if row["carry_ee_rms_mm"] is not None]
    quality = [row["final_xy_error_mm"] for row in successes]
    tilt = [row["touchdown_tilt_deg"] for row in successes if row["touchdown_tilt_deg"] is not None]
    mean_return = mean(row["total_reward"] for row in rows)
    return dict(completed=len(successes), count=len(rows),
                mean_return=mean_return, median_carry_ee_rms_mm=median(vibration) if vibration else None,
                mean_final_xy_error_mm=mean(quality) if quality else None,
                mean_touchdown_tilt_deg=mean(tilt) if tilt else None,
                preclose_contact_count=sum(row["preclose_robot_contact"] for row in rows),
                score=mean_return - 0.23 * mean(vibration or [5]) - 0.085 * mean(quality or [12.5])
                - 0.055 * mean(tilt or [10]))


def ranking(record):
    return record["completed"], record["score"]


def dump(path, payload):
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    reference_rows = reference["candidate"]["rollouts"]
    if tuple(row["seed"] for row in reference_rows) != DEVELOPMENT_SEEDS:
        raise ValueError("Need the same predeclared development cohorts")
    parent = out / "stage1_input.npz"
    shutil.copy2(args.parent, parent)
    if digest(parent) != reference["sha256"]:
        raise ValueError("Reference development rollouts and selected Stage 1 checkpoint differ")
    source = out / "source"
    source.mkdir()
    package = Path(__file__).resolve().parent
    for name in ("conservative_train.py", "control.py", "ee_policy.py", "env.py", "evaluate.py",
                 "motion_metrics.py", "observation.py", "policy.py", "reward.py", "success.py"):
        shutil.copy2(package / name, source / name)
    dump(out / "configuration.json", dict(
        parameter_names=FIELDS, training_seeds=TRAINING, development_seeds=DEVELOPMENT_SEEDS,
        proposals=PROPOSALS, workers=2, stage1_sha256=digest(parent),
        source_sha256={p.name: digest(p) for p in source.iterdir()},
        method="rank complete physical successes first; tie-break physical return minus carry vibration, placement error and tilt",
    ))
    started = time.monotonic()
    records = []
    with (out / "training.jsonl").open("x", encoding="utf-8") as train_log:
        with ProcessPoolExecutor(2, initializer=setup, initargs=(parent,)) as pool:
            for choice, parameters in enumerate(PROPOSALS):
                rows = list(pool.map(rollout, [(parameters, seed) for seed in TRAINING]))
                record = dict(choice=choice, parameters=parameters, **stats(rows), rows=rows)
                train_log.write(json.dumps(record) + "\n")
                train_log.flush()
                print("Train", choice, record["completed"], record["score"],
                      record["median_carry_ee_rms_mm"], flush=True)
                records.append(record)
    chosen = sorted(records[1:], key=ranking, reverse=True)[:2]
    parent_actor = load_ee_policy(parent)
    paths = []
    for index, record in enumerate(chosen, 1):
        model = out / f"conservative_{index:02d}.npz"
        actor_from_gains(parent_actor, record["parameters"]).save(model)
        paths.append(model)
    dump(out / "selection_training.json", dict(reference=records[0], candidates=chosen))
    results = dict(stage1=dict(**stats(reference_rows), rows=reference_rows))
    with (out / "development.jsonl").open("x", encoding="utf-8") as dev_log:
        # New process loads the ordinary policy archive for every evaluation.
        with ProcessPoolExecutor(2, initializer=setup, initargs=(parent,)) as pool:
            for model, training in zip(paths, chosen, strict=True):
                rows = []
                for row in pool.map(reloaded, [(model, seed) for seed in DEVELOPMENT_SEEDS]):
                    rows.append(row)
                    dev_log.write(json.dumps({"model": model.name, **row}) + "\n")
                    dev_log.flush()
                result = dict(**stats(rows), sha256=digest(model), parameters=training["parameters"],
                              common20=stats(rows[:20]), secondary10=stats(rows[20:]), rows=rows)
                results[model.name] = result
                print("Development", model.name, result["completed"], result["median_carry_ee_rms_mm"], flush=True)
    dump(out / "development.json", dict(**results, wall_s=time.monotonic() - started))


if __name__ == "__main__":
    main()
