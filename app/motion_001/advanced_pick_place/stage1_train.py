"""Use episodic physical reward and open-jaw disturbance to learn approach poses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import monotonic

import numpy as np

from .ee_policy import load_ee_policy
from .env import AdvancedEnv
from .motion_metrics import run_episode
from .stage1_actor import PARAMETER_NAMES, approach_actor


SCREEN = tuple(range(51000, 51005))
REFINE = tuple(range(51005, 51011))
DEV = (*range(41000, 41020), *range(48000, 48010))
BASELINE = (0.,) * 7
INITIAL = [
    BASELINE,
    (-2., 0., 1., 0., 0., 0., 0.),
    (-4., 0., 1., 0., 0., 0., 0.),
    (-6., 0., 2., 0., 0., 0., 0.),
    (-3., 0., 3., 0., 0., 0., 0.),
    (-2.5, 2.5, 1., 0., 0., 0., 0.),
    (-2.5, -2.5, 1., 0., 0., 0., 0.),
    (-3., 0., 1., 8., 0., 0., 0.),
    (-3., 0., 1., -8., 0., 0., 0.),
    (-3.5, 0., 1.5, 0., -0.10, -0.8, 0.25),
    (-2., 0., 0.5, 0., 0., -1.4, 0.5),
    (0., 0., 2.5, 0., 0., 0., 0.),
]
LOW = np.array([-8., -5., -1.5, -15., -.15, -3.5, -1.5])
HIGH = np.array([2., 5., 7., 15., .12, 3., 3.0])
NOISE = np.array([1.35, 1.35, 1.25, 4.0, .055, .75, .45])
ENV = PARENT = None


def initialize(path):
    global ENV, PARENT
    ENV = AdvancedEnv()
    PARENT = load_ee_policy(path)


def trial(job):
    parameters, seed = job
    actor = approach_actor(PARENT, parameters, ENV)
    result = run_episode(ENV, actor, seed)
    return {**result, "seed": seed}


def aggregate(rows):
    contact_rate = mean(float(row["preclose_robot_contact"]) for row in rows)
    drift = mean(float(row["preclose_xy_max_mm"]) for row in rows)
    max_drift = max(float(row["preclose_xy_max_mm"]) for row in rows)
    yaw = mean(float(row["preclose_yaw_max_deg"]) for row in rows)
    successes = sum(bool(row["success"]) for row in rows)
    raw_return = mean(float(row["total_reward"]) for row in rows)
    # A full task completion still dominates the approach term per episode.
    score = raw_return - 0.70 * drift - 0.40 * contact_rate - 0.075 * yaw
    return dict(score=score, mean_return=raw_return, completed=successes, count=len(rows),
                contact_rate=contact_rate, mean_xy_mm=drift, max_xy_mm=max_drift, mean_yaw_deg=yaw)


def grouped(pool, options, seeds, phase, log):
    jobs = [(parameters, seed) for parameters in options for seed in seeds]
    completed = []
    trials = []
    for row in pool.map(trial, jobs, chunksize=1):
        trials.append(row)
        if len(trials) == len(seeds):
            values = options[len(completed)]
            record = dict(phase=phase, parameters=list(values), **aggregate(trials), rollouts=trials)
            print(json.dumps(record), file=log, flush=True)
            print(phase, list(values), f"{record['completed']}/{record['count']}",
                  f"drift {record['mean_xy_mm']:.3f} mm reward {record['score']:.4f}", flush=True)
            completed.append(record)
            trials = []
    return completed


def eligible(options):
    maximum = max(record["completed"] for record in options)
    return sorted((record for record in options if record["completed"] >= maximum - 1),
                  key=lambda record: record["score"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(2, 3), default=3)
    parser.add_argument("--resume-screen", type=Path)
    parser.add_argument("--baseline-dev", type=Path)
    args = parser.parse_args()
    base = load_ee_policy(args.base)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    history = out / "source"
    history.mkdir()
    package = Path(__file__).resolve().parent
    for name in ("stage1_actor.py", "stage1_train.py", "motion_metrics.py", "ee_policy.py",
                 "control.py", "env.py", "success.py", "reward.py", "observation.py"):
        (history / name).write_bytes((package / name).read_bytes())
    parent = out / "parent.npz"
    parent.write_bytes(args.base.read_bytes())
    config = dict(
        method="episodic physical reward search of direct EE pose targets",
        parameter_names=PARAMETER_NAMES, proposals=INITIAL, screen_seeds=SCREEN,
        refinement_seeds=REFINE, development_seeds=DEV, noise_scale=NOISE.tolist(),
        bounds=[LOW.tolist(), HIGH.tolist()], jobs=args.jobs,
        physical_score="mean environment reward minus .70 * mean peak XY mm, .40 * preclose contact rate, .075 * mean peak yaw deg",
        parent_sha256=sha256(parent.read_bytes()).hexdigest(),
        hypothesis="Move the open fixed jaw away from the cube face during descent; shift the close pose independently.",
    )
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    start = monotonic()
    with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(parent,)) as pool:
        with (out / "training.jsonl").open("x", encoding="utf-8") as log:
            if args.resume_screen:
                screened = [row for row in map(json.loads, args.resume_screen.read_text(encoding="utf-8").splitlines())
                            if row["phase"] == "screen"]
            else:
                screened = grouped(pool, INITIAL, SCREEN, "screen", log)
            centers = eligible(screened)
            top = np.asarray(centers[0]["parameters"])
            approach_actor(base, top).save(out / "screen_best.npz")
            rng = np.random.default_rng(91208)
            refinement = [BASELINE, *[tuple(record["parameters"]) for record in centers[:3]
                                      if tuple(record["parameters"]) != BASELINE]]
            refinement += [tuple(np.clip(top + noise * NOISE, LOW, HIGH)) for noise in rng.standard_normal((4, len(top)))]
            trained = grouped(pool, refinement, REFINE, "refine", log)
        chosen = eligible(trained)[0]
        values = chosen["parameters"]
        artifact = out / "policy.npz"
        approach_actor(base, values).save(artifact)
        with (out / "development.jsonl").open("x", encoding="utf-8") as stream:
            experiments = {}
            if args.baseline_dev:
                raw = json.loads(args.baseline_dev.read_text(encoding="utf-8"))
                data = raw["rows"] if isinstance(raw, dict) else raw
                if tuple(row["seed"] for row in data) != DEV:
                    raise ValueError("Baseline development seeds do not match paired development cohorts")
                experiments["baseline"] = dict(**aggregate(data), rollouts=data)
            else:
                experiments["baseline"] = grouped(pool, [BASELINE], DEV, "dev_baseline", stream)[0]
            experiments["candidate"] = grouped(pool, [values], DEV, "dev_candidate", stream)[0]
        result = dict(**experiments, parameters=values, learned_training_score=chosen["score"],
                      sha256=sha256(artifact.read_bytes()).hexdigest(), wall_s=monotonic() - start)
        (out / "development.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
