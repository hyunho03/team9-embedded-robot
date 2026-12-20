"""Re-select only carry interpolation on a frozen placement policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .conservative_train import digest, dump, ranking, stats
from .ee_policy import load_ee_policy
from .env import AdvancedEnv
from .motion_metrics import DEVELOPMENT_SEEDS, run_episode
from .policy import load_actor


CASES = tuple((seed, None) for seed in range(55200, 55206)) + (
    (55206, (.272, -.058, -.766)), (55207, (.272, .058, .766)),
    (55208, (.328, -.058, .750)), (55209, (.328, .058, -.750)),
    (55210, (.272, .058, -.752)), (55211, (.328, -.058, -.754)),
)
STRENGTHS = (.20, .45, .70, .85, .95)
PARENT = ENV = None


def setup(path):
    global PARENT, ENV
    PARENT = load_ee_policy(path)
    ENV = AdvancedEnv(servo_mode="policy")


def calibrate(parent, fraction):
    profile = parent.servo_profile.copy()
    profile[4] = fraction
    return parent.with_servo_profile(profile)


def train(job):
    fraction, (seed, pose) = job
    return run_episode(ENV, calibrate(PARENT, fraction).bind(ENV), seed, pose=pose)


def develop(job):
    path, seed = job
    return run_episode(ENV, load_actor(path, ENV), seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    parent = out / "parent.npz"
    shutil.copy2(args.parent, parent)
    source = out / "source"
    source.mkdir()
    package = Path(__file__).resolve().parent
    for module in ("carry_recalibrate.py", "conservative_train.py", "ee_policy.py",
                   "env.py", "evaluate.py", "motion_metrics.py"):
        shutil.copy2(package / module, source / module)
    policy = load_ee_policy(parent)
    original = float(policy.servo_profile[4])
    population = tuple(dict.fromkeys([original, *STRENGTHS]))
    old_rows = [r for r in map(json.loads, args.reference.read_text(encoding="utf-8").splitlines())
                if r["name"] == args.parent.stem]
    if tuple(r["seed"] for r in old_rows) != DEVELOPMENT_SEEDS:
        raise ValueError("Parent development seeds must match")
    dump(out / "configuration.json", dict(
        parent_sha256=digest(parent), original_fraction=original, tested_fractions=population,
        training_cases=CASES, development_seeds=DEVELOPMENT_SEEDS, workers=2,
        method="select by full success then environment return minus carry RMS, center error and tilt",
        source_sha256={module.name: digest(module) for module in source.iterdir()},
    ))
    tick = time.monotonic()
    all_training = []
    with ProcessPoolExecutor(2, initializer=setup, initargs=(parent,)) as pool:
        with (out / "training.jsonl").open("x", encoding="utf-8") as logfile:
            for fraction in population:
                rows = list(pool.map(train, [(fraction, case) for case in CASES]))
                record = dict(fraction=fraction, **stats(rows), rows=rows)
                print(json.dumps(record), file=logfile, flush=True)
                print("train", fraction, record["completed"], record["score"], flush=True)
                all_training.append(record)
    choice = max(all_training[1:], key=ranking)
    artifact = out / "alternative.npz"
    calibrate(policy, choice["fraction"]).save(artifact)
    reloaded = load_ee_policy(artifact)
    np.testing.assert_array_equal(policy.trajectories, reloaded.trajectories)
    np.testing.assert_array_equal(policy.offsets, reloaded.offsets)
    np.testing.assert_array_equal(np.delete(policy.servo_profile, 4), np.delete(reloaded.servo_profile, 4))
    dump(out / "training_selection.json", dict(original=all_training[0], alternative=choice,
                                                sha256=digest(artifact)))
    dev_rows = []
    with (out / "development.jsonl").open("x", encoding="utf-8") as log:
        with ProcessPoolExecutor(2, initializer=setup, initargs=(parent,)) as pool:
            for row in pool.map(develop, [(artifact, seed) for seed in DEVELOPMENT_SEEDS]):
                dev_rows.append(row)
                print(json.dumps(row), file=log, flush=True)
    comparison = dict(original=dict(fraction=original, **stats(old_rows), rows=old_rows),
                      alternative=dict(fraction=choice["fraction"], **stats(dev_rows), rows=dev_rows),
                      wall_s=time.monotonic() - tick)
    comparison["selected"] = max(("original", "alternative"), key=lambda name: ranking(comparison[name]))
    dump(out / "development.json", comparison)
    print("development", comparison["selected"], comparison["original"]["completed"],
          comparison["alternative"]["completed"], flush=True)


if __name__ == "__main__":
    main()
