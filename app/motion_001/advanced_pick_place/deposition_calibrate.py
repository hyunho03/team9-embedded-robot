"""Fit signed grasp-placement bias corrections using held-out training physics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .deposition_train import preserve
from .ee_policy import NORMAL, EEPolicy, load_ee_policy
from .env import AdvancedEnv
from .motion_metrics import run_episode
from .settling_train import DEV_SEEDS, compare, digest, write


SEEDS = tuple(range(52400, 52412))
GOAL = np.array([0.390, 0.0])
LOCAL_SEEDS = tuple(range(52500, 52512))


def features(contexts):
    x, y, yaw = np.asarray(contexts).T
    return np.stack((np.ones_like(x), (x - 0.300) / 0.030, y / 0.060,
                     np.sin(4 * yaw), np.cos(4 * yaw)), axis=1)


def jaw_frames(actor, contexts):
    """Project the learned, seating-specific jaw axis onto the table plane."""
    frames = []
    for x, y, yaw in contexts:
        observation = np.array([0.0, x, y, np.sin(4 * yaw), np.cos(4 * yaw)])
        direction = actor.targets_for(observation)[-3, NORMAL][:2]
        norm = float(np.linalg.norm(direction))
        axis = direction / norm if norm > 1e-6 else np.array([1.0, 0.0])
        frames.append([axis, [-axis[1], axis[0]]])
    return np.asarray(frames)


def calibrated(actor, coefficients, gain, *, local=False):
    if gain == 0:
        return actor
    change = features(actor.contexts) @ coefficients * gain
    if local:
        change = np.einsum("ni,nij->nj", change, jaw_frames(actor, actor.contexts))
    change = np.clip(change, -0.0025, 0.0025)
    demonstration = actor.trajectories.copy()
    demonstration[:, 5:, :2] += change[:, None, :]
    return EEPolicy(actor.contexts, demonstration, actor.pose_frames, actor.offsets,
                    actor.bandwidth, servo_profile=actor.servo_profile)


_actor = None
_env = None
_cache = None
_local = False


def setup(path, local):
    global _actor, _env, _cache, _local
    _actor, _env, _cache = load_ee_policy(path), AdvancedEnv(servo_mode="policy"), {}
    _local = local


def run(item):
    name, seed, coefficients, gain = item
    if name not in _cache:
        _cache[name] = calibrated(_actor, coefficients, gain, local=_local)
    row = run_episode(_env, _cache[name].bind(_env), seed)
    delta = _env.last_sample["cube_pos"][:2] - GOAL
    row.update(
        name=name, signed_final_xy_mm=(1000 * delta).tolist(),
        final_center_error_mm=float(1000 * np.linalg.norm(delta)),
    )
    start, end = row.get("stable_setdown_s"), row.get("release_s")
    row["stable_to_release_s"] = end - start if end is not None and start is not None else None
    return row


def fit(rows, actor, *, local=False):
    successes = [row for row in rows if row["success"]]
    if len(successes) < 4:
        raise RuntimeError("Insufficient physical placements for signed calibration.")
    contexts = [[row["initial_x_m"], row["initial_y_m"], row["initial_yaw_rad"]] for row in successes]
    displacement = -0.001 * np.array([row["signed_final_xy_mm"] for row in successes])
    if local:
        displacement = np.einsum("nij,nj->ni", jaw_frames(actor, contexts), displacement)
    x = features(contexts)
    median = np.vstack((np.median(displacement, axis=0), np.zeros((4, 2))))
    ridge = np.linalg.solve(x.T @ x + np.diag([0.02, 3.5, 3.5, 4.0, 4.0]), x.T @ displacement)
    return median, ridge


def evaluate(pool, name, seeds, fit, gain):
    return list(pool.map(run, ((name, seed, fit, gain) for seed in seeds)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--paired-reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, choices=(2, 3), default=2)
    parser.add_argument("--local-jaw", action="store_true")
    args = parser.parse_args()
    output = args.output
    preserve(output, args.parent, args.paired_reference)
    path = output / "configuration.json"
    config = json.loads(path.read_text())
    configs = {
        "median_40": ("median", 0.40), "median_70": ("median", 0.70), "median_100": ("median", 1.0),
        "ridge_55": ("ridge", 0.55), "ridge_85": ("ridge", 0.85),
    }
    seeds = LOCAL_SEEDS if args.local_jaw else SEEDS
    if args.local_jaw:
        configs = {
            "jaw_median_50": ("median", 0.50), "jaw_ridge_35": ("ridge", 0.35),
            "jaw_ridge_60": ("ridge", 0.60), "jaw_ridge_85": ("ridge", 0.85),
        }
    config.update(training_seeds=seeds, population=configs,
                  translation_frame="learned horizontal seating jaw axis" if args.local_jaw else "base frame",
                  parent_policy_sha256=digest(args.parent), parent_role="frozen refined development actor")
    write(path, config)

    previous = [json.loads(line) for line in args.paired_reference.read_text().splitlines()]
    groups = {name: [row for row in previous if row["name"] == name] for name in ("baseline", "stage1")}
    if any(tuple(row["seed"] for row in rows) != DEV_SEEDS for rows in groups.values()):
        raise ValueError("Expected one prior baseline/stage1 row per paired development seed.")
    parent = output / "stage1_input.npz"
    actor = load_ee_policy(parent)
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=setup, initargs=(parent, args.local_jaw)) as pool:
        samples = evaluate(pool, "unchanged", seeds, np.zeros((5, 2)), 0)
        median, ridge = fit(samples, actor, local=args.local_jaw)
        coefficients = {"median": median, "ridge": ridge}
        write(output / "signed_fit.json", {
            "median_coefficients_m": median.tolist(), "ridge_coefficients_m": ridge.tolist(),
            "correction_frame": config["translation_frame"],
            "coefficient_order": ["intercept", "centered_x", "centered_y", "sin_4yaw", "cos_4yaw"],
            "actual_training_rollouts": samples,
        })
        scored = {}
        with (output / "optimization.jsonl").open("x", encoding="utf-8") as stream:
            print(json.dumps(dict(name="unchanged", **compare(samples), trials=samples)), file=stream, flush=True)
            for name, (kind, gain) in configs.items():
                rows = evaluate(pool, name, seeds, coefficients[kind], gain)
                scored[name] = compare(rows)
                print(json.dumps(dict(name=name, **scored[name], trials=rows)), file=stream, flush=True)
                print(name, scored[name]["successes"], scored[name]["successful_final_center_error_mm"], flush=True)
        # Default to complete success. For equal success, prioritize the
        # measured placement metric this refinement was trained to improve.
        def rank(result):
            metric = result["successful_final_center_error_mm"]
            if metric is None:
                return result["successes"], -1e9, result["score"]
            return result["successes"], -metric["mean"], result["score"]

        finalists = sorted(scored, key=lambda name: rank(scored[name]), reverse=True)[:2]
        with (output / "development.jsonl").open("x", encoding="utf-8") as stream:
            for group in groups.values():
                for row in group:
                    print(json.dumps(row), file=stream, flush=True)
            for name in finalists:
                kind, gain = configs[name]
                calibrated(actor, coefficients[kind], gain, local=args.local_jaw).save(output / f"{name}.npz")
                write(output / f"{name}_servo.json", {"mode": "policy"})
                groups[name] = []
                for row in pool.map(run, ((name, seed, coefficients[kind], gain) for seed in DEV_SEEDS)):
                    groups[name].append(row)
                    print(json.dumps(row), file=stream, flush=True)
                print(f"{name}: {sum(row['success'] for row in groups[name])}/{len(DEV_SEEDS)}", flush=True)
    results = {name: dict(**compare(group), common20=compare(group[:20]), secondary10=compare(group[20:]))
               for name, group in groups.items()}
    selected = max(finalists, key=lambda name: rank(results[name]))
    write(output / "selection.json", {
        "selected": selected, "development": results,
        "policy_sha256": digest(output / f"{selected}.npz"),
        "servo_sha256": digest(output / f"{selected}_servo.json"),
    })


if __name__ == "__main__":
    main()
