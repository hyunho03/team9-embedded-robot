"""Fit separated seating, opening and retreat landmarks by physical return."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np

from .ee_policy import DURATION, JAW, RATE, EEPolicy, load_ee_policy
from .env import AdvancedEnv
from .motion_metrics import run_episode
from .settling_train import DEV_SEEDS, compare, digest, ranking, write


SEEDS = tuple(range(52200, 52212))
# Hold fractions/seconds/meters/radians in actor coordinates.  Each
# proposal separates jaw opening from the final simultaneous retreat.
POPULATION = (
    (0.94, 0.0, 0.0, 0.12, 0.00, 0.62, 0.12, 0.0, 0.0000, 0.0000),
    (1.00, 0.0, 0.0, 0.24, 0.25, 0.58, 0.13, 0.0, 0.0009, -0.0004),
    (0.92, 0.004, 0.32, 0.14, 0.28, 0.55, 0.14, -0.004, 0.0012, -0.0004),
    (0.88, 0.006, 0.38, 0.20, 0.20, 0.63, 0.11, -0.008, 0.0005, -0.0007),
    (0.84, 0.003, 0.28, 0.08, 0.48, 0.42, 0.18, -0.004, 0.0015, -0.0003),
    (0.97, 0.004, 0.30, 0.18, 0.43, 0.48, 0.16, -0.002, 0.0012, -0.0005),
)


def deposition_actor(actor, parameters):
    (fraction, lead_z, lead_time, dwell, release_mix, release_time,
     release_rate, closing_delta, seating_x, seating_z) = parameters
    demonstration = actor.trajectories + actor.offsets[None]
    seating = demonstration[:, 5].copy()
    seating[:, [0, 2]] += [seating_x, seating_z]
    seating[:, RATE] *= 0.85
    seating[:, JAW] += closing_delta
    seating[:, DURATION] += dwell

    # Use demonstration-relative poses for the opening landmark. Select
    # the blend and whether to include a low landing approach on reward.
    withdrawal = demonstration[:, 6]
    opening = (1.0 - release_mix) * seating + release_mix * withdrawal
    opening[:, JAW] = withdrawal[:, JAW]
    opening[:, RATE] = release_rate
    opening[:, DURATION] = release_time
    landmarks = [demonstration[:, :5]]
    if lead_time > 0:
        lifted = seating.copy()
        lifted[:, 2] += lead_z
        lifted[:, DURATION] = lead_time
        landmarks.append(lifted[:, None])
    landmarks.extend(row[:, None] for row in (seating, opening, withdrawal))
    staged = np.concatenate(landmarks, axis=1)
    profile = np.zeros(staged.shape[1])
    profile[4] = fraction
    return EEPolicy(
        actor.contexts, staged, [*actor.pose_frames[:5], *([False] * (staged.shape[1] - 5))],
        np.zeros(staged.shape[1:]), actor.bandwidth, servo_profile=profile,
    )


_parent = None
_env = None
_actors = None


def initialize(path):
    global _parent, _env, _actors
    _parent, _env, _actors = load_ee_policy(path), AdvancedEnv(servo_mode="policy"), {}


def run(job):
    name, seed, parameters = job
    key = tuple(parameters)
    if key not in _actors:
        _actors[key] = deposition_actor(_parent, parameters)
    actor = _actors[key].bind(_env)
    row = run_episode(_env, actor, seed)
    release, setdown = row.get("release_s"), row.get("stable_setdown_s")
    row["final_center_error_mm"] = row["final_xy_error_mm"]
    row["stable_to_release_s"] = release - setdown if release is not None and setdown is not None else None
    row["name"] = name
    return row


def fit(pool, output):
    records = []
    rng = np.random.default_rng(773415)
    population = POPULATION
    with (output / "optimization.jsonl").open("x", encoding="utf-8") as stream:
        for generation in range(2):
            for number, parameters in enumerate(population):
                trials = list(pool.map(run, (("training", seed, parameters) for seed in SEEDS)))
                result = dict(generation=generation, proposal=number, parameters=list(parameters),
                              **compare(trials), trials=trials)
                print(json.dumps(result), file=stream, flush=True)
                print(f"Generation {generation} proposal {number}: "
                      f"{result['successes']}/{len(SEEDS)}; score {result['score']:.4f}", flush=True)
                records.append(result)
            elite = max(records, key=ranking)
            center = np.asarray(elite["parameters"])
            spread = np.array([0.012, 0.0003, 0.025, 0.06, 0.065, 0.05, 0.018, 0.002, 0.00035, 0.0003])
            refined = center + rng.normal(size=(3, len(center))) * spread
            refined[:, 0] = np.clip(refined[:, 0], 0.84, 1.0)
            refined[:, 2] = np.maximum(0.0, refined[:, 2])
            refined[:, 4] = np.clip(refined[:, 4], 0.0, 0.65)
            population = refined
    return sorted(records, key=ranking, reverse=True)[:2]


def preserve(output, parent, paired):
    output.mkdir(parents=True, exist_ok=False)
    source = output / "source_snapshot"
    source.mkdir()
    package = Path(__file__).resolve().parent
    for path in sorted(package.glob("*.py")):
        shutil.copy2(path, source / path.name)
    shutil.copytree(package / "models", source / "models")
    if (package / "contracts").is_dir():
        shutil.copytree(package / "contracts", source / "contracts")
    shutil.copy2(parent, output / "stage1_input.npz")
    shutil.copy2(paired, output / "paired_reference_input.jsonl")
    write(output / "configuration.json", {
        "training_started_utc": datetime.now(timezone.utc).isoformat(),
        "training_seeds": SEEDS, "development_seeds": DEV_SEEDS, "population": POPULATION,
        "stage1_sha256": digest(output / "stage1_input.npz"),
        "baseline_and_stage1_development_reference_sha256": digest(output / "paired_reference_input.jsonl"),
        "source_sha256": {
            path.relative_to(source).as_posix(): digest(path)
            for path in sorted(source.rglob("*")) if path.is_file()
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--paired-reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, choices=(2, 3), default=3)
    args = parser.parse_args()
    output = args.output
    preserve(output, args.parent, args.paired_reference)
    parent = output / "stage1_input.npz"
    actor = load_ee_policy(parent)
    previous = [json.loads(line) for line in (output / "paired_reference_input.jsonl").read_text().splitlines()]
    groups = {name: [row for row in previous if row["name"] == name] for name in ("baseline", "stage1")}
    if any(tuple(row["seed"] for row in rows) != DEV_SEEDS for rows in groups.values()):
        raise ValueError("Paired reference does not cover the exact matched development seeds once.")
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize, initargs=(parent,)) as pool:
        leaders = fit(pool, output)
        with (output / "development.jsonl").open("x", encoding="utf-8") as stream:
            for rows in groups.values():
                for row in rows:
                    print(json.dumps(row), file=stream, flush=True)
            for index, elite in enumerate(leaders, start=1):
                name = f"deposition_{index:02d}"
                parameters = elite["parameters"]
                deposition_actor(actor, parameters).save(output / f"{name}.npz")
                write(output / f"{name}_servo.json", {"mode": "policy"})
                rows = []
                for row in pool.map(run, ((name, seed, parameters) for seed in DEV_SEEDS)):
                    rows.append(row)
                    print(json.dumps(row), file=stream, flush=True)
                groups[name] = rows
                print(f"{name}: {sum(row['success'] for row in rows)}/{len(DEV_SEEDS)}", flush=True)
    results = {name: {**compare(rows), "common20": compare(rows[:20]), "secondary10": compare(rows[20:])}
               for name, rows in groups.items()}
    selected = max((name for name in results if name.startswith("deposition_")),
                   key=lambda name: ranking(results[name]))
    write(output / "selection.json", {
        "selected": selected, "development": results,
        "policy_sha256": digest(output / f"{selected}.npz"),
        "servo_sha256": digest(output / f"{selected}_servo.json"),
    })


if __name__ == "__main__":
    main()
