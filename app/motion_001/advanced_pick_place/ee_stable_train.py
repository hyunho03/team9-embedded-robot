"""Optimize EE touchdown and withdrawal outputs on a disjoint physical cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .ee_policy import DURATION, JAW, RATE, EEPolicy
from .ee_train import demonstration_inputs, init_worker, score, try_parameters
from .env import AdvancedEnv


TRAIN_SEEDS = tuple(range(47200, 47216))
DEVELOPMENT_SEEDS = (*range(41000, 41020), *range(48000, 48010))
RNG_SEED = 892661


def preserve_sources(output, fitted, sources, checkpoint):
    package = Path(__file__).resolve().parent
    snapshot = output / "source_snapshot"
    snapshot.mkdir()
    source_names = (
        "ee_stable_train.py", "ee_train.py", "ee_policy.py", "env.py",
        "control.py", "observation.py", "success.py", "reward.py",
    )
    for name in source_names:
        shutil.copy2(package / name, snapshot / name)
    shutil.copytree(package / "models", snapshot / "models")
    hashes = {
        path.relative_to(snapshot).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(snapshot.rglob("*")) if path.is_file()
    }
    (output / "training.json").write_text(json.dumps({
        "demonstrations": len(fitted.contexts), "demonstration_sources": sources,
        "training_seeds": TRAIN_SEEDS, "development_seeds": DEVELOPMENT_SEEDS,
        "exploration_seed": RNG_SEED, "physics_step_s": 0.002,
        "control_step_s": 0.05, "source_sha256": hashes,
        "official_predecessor_summary_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }, indent=2), encoding="utf-8")


def offsets_from_parameters(values, shape):
    """Project optimizer variables to the actor's direct EE outputs."""
    carry_rate, touchdown_rate, dwell, height, alignment, grip, withdrawal, lift = values
    offsets = np.zeros(shape)
    offsets[4, RATE] = carry_rate
    offsets[5, RATE] = touchdown_rate
    offsets[5, DURATION] = dwell
    offsets[5, 2] = height
    offsets[5, 8] = alignment
    offsets[5, JAW] = grip
    offsets[6, RATE] = withdrawal
    offsets[6, 2] = lift
    return offsets


def fit_candidates(pool, baseline, output):
    rng = np.random.default_rng(RNG_SEED)
    # The population varies support dwell jointly with seating height,
    # wrist approach axis and release departure. All values are conservative
    # perturbations of physical demonstration labels.
    seed_population = np.array([
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, -0.025, 0.22, 0, 0, 0, -0.035, -0.0008],
        [0, -0.030, 0.24, 0.0004, 0.022, -0.004, -0.030, -0.0012],
        [0, -0.020, 0.32, -0.0005, -0.014, -0.005, -0.025, -0.0005],
        [-0.025, -0.030, 0.33, 0.0008, -0.022, -0.009, -0.040, -0.0013],
        [-0.035, -0.015, 0.20, -0.0009, 0.015, -0.005, -0.055, -0.0015],
    ])
    best_nonzero = None
    history = []
    for generation in range(2):
        if generation == 0:
            parameters = seed_population
        else:
            parent = best_nonzero["parameters"]
            spread = np.array([0.009, 0.009, 0.07, 0.0005, 0.008, 0.003, 0.012, 0.0005])
            delta = rng.normal(size=(2, len(spread))) * spread
            parameters = np.r_[parent + delta, parent - delta]
        offsets = [offsets_from_parameters(values, baseline.offsets.shape) for values in parameters]
        jobs = ((seed, candidate) for candidate in offsets for seed in TRAIN_SEEDS)
        rows = list(pool.map(try_parameters, jobs))
        chunks = [rows[i : i + len(TRAIN_SEEDS)] for i in range(0, len(rows), len(TRAIN_SEEDS))]
        records = [
            dict(generation=generation, parameters=values.tolist(), score=score(trials),
                 successes=sum(row["success"] for row in trials), rollouts=trials)
            for values, trials in zip(parameters, chunks, strict=True)
        ]
        history.extend(records)
        best_nonzero = max(
            (record for record in history if any(record["parameters"])),
            key=lambda record: (record["successes"], record["score"]),
        )
        with (output / "search.jsonl").open("a", encoding="utf-8") as stream:
            for record in records:
                print(json.dumps(record), file=stream, flush=True)
        print(f"EE stable generation {generation}: "
              f"{best_nonzero['successes']}/{len(TRAIN_SEEDS)} score {best_nonzero['score']:.5f}", flush=True)

    distinct = sorted((record for record in history if any(record["parameters"])),
                      key=lambda record: (record["successes"], record["score"]), reverse=True)
    finalists = {}
    for index, record in enumerate(distinct[:2], start=1):
        name = f"reward_candidate_{index:02d}"
        candidate = offsets_from_parameters(record["parameters"], baseline.offsets.shape)
        baseline.with_offsets(candidate).save(output / f"{name}.npz")
        finalists[name] = candidate
    return finalists


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    while not args.after.is_file():
        time.sleep(10)
    predecessor = json.loads(args.after.read_text(encoding="utf-8"))
    print(f"Previous official summary verified at {args.after}", flush=True)
    if not isinstance(predecessor, dict):
        raise ValueError("Expected the completed predecessor summary.")
    args.output.mkdir(parents=True, exist_ok=False)
    env = AdvancedEnv()
    try:
        env.reset(seed=35000)
        contexts, trajectories, sources = demonstration_inputs(env)
    finally:
        env.close()
    actor = EEPolicy(contexts, trajectories, [True] * 4 + [False] * 3,
                     np.zeros(trajectories.shape[1:]), [0.016, 0.025, 0.28])
    preserve_sources(args.output, actor, sources, args.after)
    actor.save(args.output / "imitation.npz")
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=init_worker, initargs=(actor,)) as pool:
        candidates = fit_candidates(pool, actor, args.output)
        summaries = {}
        with (args.output / "development.jsonl").open("x", encoding="utf-8") as stream:
            for name, offsets in candidates.items():
                jobs = ((seed, offsets) for seed in DEVELOPMENT_SEEDS)
                trials = []
                for row in pool.map(try_parameters, jobs):
                    trials.append(row)
                    print(json.dumps(dict(candidate=name, **row)), file=stream, flush=True)
                summaries[name] = {
                    "matched20": sum(row["success"] for row in trials[:20]),
                    "secondary10": sum(row["success"] for row in trials[20:]),
                    "score": score(trials), "model_sha256": hashlib.sha256(
                        (args.output / f"{name}.npz").read_bytes()).hexdigest(),
                }
                print(f"{name}: {summaries[name]}", flush=True)
    selected = max(summaries, key=lambda name: (
        summaries[name]["matched20"] + summaries[name]["secondary10"], summaries[name]["score"],
    ))
    (args.output / "selection.json").write_text(json.dumps(
        {"selected": selected, "candidates": summaries}, indent=2,
    ), encoding="utf-8")


if __name__ == "__main__":
    main()
