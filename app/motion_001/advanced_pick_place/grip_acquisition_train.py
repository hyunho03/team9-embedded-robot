"""Fit grip acquisition targets while preserving the learned pregrasp path."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
from statistics import mean
import time

import numpy as np

from .conservative_train import digest, dump, stats
from .ee_policy import DISTAL, JAW, NORMAL, POSITION, EEPolicy, load_ee_policy
from .env import AdvancedEnv
from .motion_metrics import DEVELOPMENT_SEEDS, run_episode
from .policy import load_actor


FIELDS = ("jaw_normal_mm", "approach_tangent_mm", "z_mm", "jaw_angle_rad", "pitch_deg")
BASE = (0.,) * len(FIELDS)
PROPOSALS = (
    BASE,
    (0.8, 0., -0.25, 0., 0.),
    (0.8, 0., -0.25, -0.010, 0.),
    (-0.8, 0., 0.20, -0.012, 0.),
    (0., 0., 0.40, -0.014, 0.),
    (0., 0., -0.45, 0.010, 0.),
    (0., -0.8, 0.25, -0.007, 0.),
    (0., 0.8, -0.20, -0.007, 0.),
    (0.4, 0., 0., -0.010, 1.75),
    (0.4, 0., 0., -0.010, -1.75),
)
SCREEN = tuple((seed, None) for seed in range(55000, 55006))
FINAL = tuple((seed, None) for seed in range(55100, 55108)) + (
    (55108, (0.270, -0.060, -0.68)), (55109, (0.270, 0.060, 0.22)),
    (55110, (0.330, -0.060, 0.67)), (55111, (0.330, 0.060, -0.28)),
    (55112, (0.330, -0.060, -0.61)), (55113, (0.270, 0.060, 0.65)),
)
PARENT = ALTERNATE = ENV = None


def _normalize(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def acquire_actor(parent, parameters, env=None):
    """Modify only the learned close target, with the fixed conservative carry profile."""
    side, tangent, z, closure, pitch = parameters
    priors = parent.trajectories.copy()
    normal = _normalize(priors[:, 2, NORMAL])
    normal_xy = _normalize(normal * [1, 1, 0])
    distal = _normalize(priors[:, 2, DISTAL])
    travel = _normalize(np.cross(normal_xy, [0, 0, 1]))
    travel *= np.where(np.sum(travel * distal, axis=1, keepdims=True) >= 0, 1, -1)
    priors[:, 2, POSITION] += .001 * (side * normal_xy + tangent * travel + np.array([0., 0., z]))
    if pitch:
        angle = np.deg2rad(pitch)
        original = priors[:, 2, DISTAL].copy()
        priors[:, 2, DISTAL] = (
            original * np.cos(angle) + np.cross(normal, original) * np.sin(angle)
            + normal * np.sum(normal * original, axis=1, keepdims=True) * (1 - np.cos(angle))
        )
    priors[:, 2, JAW] += closure
    profile = np.zeros(len(parent.pose_frames))
    profile[4] = 0.35
    return EEPolicy(parent.contexts, priors, parent.pose_frames, parent.offsets,
                    parent.bandwidth, env, servo_profile=profile)


def setup(path, alternate):
    global PARENT, ALTERNATE, ENV
    PARENT = load_ee_policy(path)
    ALTERNATE = load_ee_policy(alternate)
    ENV = AdvancedEnv(servo_mode="policy")


def rollout(job):
    parameters, (seed, pose) = job
    actor = ALTERNATE.bind(ENV) if parameters is None else acquire_actor(PARENT, parameters, ENV)
    return run_episode(ENV, actor, seed, pose=pose)


def reloaded(job):
    path, seed = job
    return run_episode(ENV, load_actor(path, ENV), seed)


def compare(rows):
    result = stats(rows)
    drift = [row["carry_relative_drift_mm"] for row in rows if row["carry_relative_drift_mm"] is not None]
    result["mean_carry_slip_mm"] = mean(drift) if drift else None
    result["score"] -= .11 * mean(drift or [10])
    return result


def rank(row):
    return row["completed"], row["score"]


def cohort(pool, options, places, label, logfile):
    records = []
    for option in options:
        rows = list(pool.map(rollout, [(option, place) for place in places]))
        record = dict(phase=label, parameters=option, **compare(rows), rows=rows)
        records.append(record)
        print(json.dumps(record), file=logfile, flush=True)
        print(label, option, f"{record['completed']}/{record['count']}",
              "reward", record["score"], "slip_mm", record["mean_carry_slip_mm"], flush=True)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--alternate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    alt = out / "prior_best.npz"
    parent = out / "stage1_input.npz"
    shutil.copy2(args.parent, parent)
    shutil.copy2(args.alternate, alt)
    dev = json.loads(args.reference.read_text(encoding="utf-8"))
    ref_hash = digest(alt)
    reference = next(row for row in dev.values() if isinstance(row, dict) and row.get("sha256") == ref_hash)
    if tuple(row["seed"] for row in reference["rows"]) != DEVELOPMENT_SEEDS:
        raise ValueError("Reference uses different development seeds")
    package = Path(__file__).resolve().parent
    snapshot = out / "source"
    snapshot.mkdir()
    for name in ("grip_acquisition_train.py", "conservative_train.py", "ee_policy.py", "env.py",
                 "control.py", "motion_metrics.py", "evaluate.py", "policy.py", "success.py", "reward.py"):
        shutil.copy2(package / name, snapshot / name)
    dump(out / "config.json", dict(
        field_names=FIELDS, stage1_sha256=digest(parent), previous_best_sha256=ref_hash,
        proposals=PROPOSALS, screen=SCREEN, refinement=FINAL, development_seeds=DEVELOPMENT_SEEDS,
        workers=2, method="complete physical success and return; secondary penalty for measurable carry slip and placement error",
        source_sha256={p.name: digest(p) for p in snapshot.iterdir()},
    ))
    tick = time.monotonic()
    with (out / "training.jsonl").open("x", encoding="utf-8") as stream:
        with ProcessPoolExecutor(2, initializer=setup, initargs=(parent, alt)) as pool:
            first = cohort(pool, PROPOSALS, SCREEN, "screen", stream)
            leaders = sorted(first[1:], key=rank, reverse=True)[:2]
            selected = cohort(pool, [BASE, None, *[row["parameters"] for row in leaders]], FINAL, "refine", stream)
    new = sorted(selected[2:], key=rank, reverse=True)
    source_actor = load_ee_policy(parent)
    models = []
    for index, choice in enumerate(new, start=1):
        filename = out / f"grip_{index:02d}.npz"
        acquire_actor(source_actor, choice["parameters"]).save(filename)
        saved = load_ee_policy(filename)
        np.testing.assert_array_equal(saved.trajectories[:, :2], source_actor.trajectories[:, :2])
        models.append(filename)
    dump(out / "selection.json", dict(previous=selected[1], pure_035=selected[0], candidates=new))
    result = dict(reference=reference)
    with (out / "development.jsonl").open("x", encoding="utf-8") as log:
        with ProcessPoolExecutor(2, initializer=setup, initargs=(parent, alt)) as pool:
            for model, choice in zip(models, new, strict=True):
                rows = []
                for row in pool.map(reloaded, [(model, seed) for seed in DEVELOPMENT_SEEDS]):
                    rows.append(row)
                    print(json.dumps({"model":model.name, **row}), file=log, flush=True)
                result[model.name] = dict(**compare(rows), parameters=choice["parameters"],
                                          sha256=digest(model), rows=rows)
                print("Development", model.name, result[model.name]["completed"], flush=True)
    dump(out / "development.json", dict(**result, wall_s=time.monotonic() - tick))


if __name__ == "__main__":
    main()
