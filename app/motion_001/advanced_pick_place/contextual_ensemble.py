"""Learn a contextual bandit over pre-trained direct EE actors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from statistics import mean, median

import numpy as np

from .ee_policy import EEPolicy, load_ee_policy
from .env import AdvancedEnv
from .motion_metrics import DEVELOPMENT_SEEDS, run_episode


FORMAT = "contextual_ee_expert_actor_v1"
TRAIN_SEEDS = tuple(range(56000, 56054))
FEATURES = ("intercept", "x", "y", "sin4yaw", "cos4yaw", "xy", "y_cos4yaw", "x_cos4yaw")
PENALTIES = (2.0, 8.0, 20.0)
QUALITY_WEIGHTS = (0.05, 0.15, 0.35)
EXPERTS = (
    "runs/stage1_001/policy.npz", "runs/deposition_001/deposition_01.npz",
    "runs/landing_refine_001/dwell_search_recalibrated/alternate_035.npz",
)
ENV = ACTORS = None


def features(context):
    x, y, sine, cosine = np.moveaxis(np.asarray(context, dtype=float), -1, 0)
    x = (x - 0.30) / 0.03
    y = y / 0.06
    return np.stack((np.ones_like(x), x, y, sine, cosine, x * y, y * cosine, x * cosine), axis=-1)


def sigmoid(value):
    return 1.0 / (1.0 + np.exp(-np.clip(value, -40, 40)))


def fit(features_, targets, quality, regularization):
    dimension = features_.shape[1]
    ridge = np.eye(dimension) * regularization
    ridge[0, 0] = 0.30
    weights = np.zeros((dimension, targets.shape[1]))
    for _ in range(20):
        probability = sigmoid(features_ @ weights)
        gradient = features_.T @ (probability - targets) + ridge @ weights
        curvature = probability * (1.0 - probability)
        hessian = np.einsum("ni,nj,nk->kij", features_, features_, curvature) + ridge
        update = np.linalg.solve(hessian, gradient.T[..., None])[..., 0].T
        weights -= update
        if np.max(np.abs(update)) < 1e-8:
            break
    strength = np.linalg.solve(features_.T @ features_ + ridge, features_.T @ quality)
    return weights, strength


def ranking(probability, qualities, tradeoff):
    return probability + tradeoff * np.clip(qualities, -1, 1)


class Ensemble:
    """Use one learned contextual expert choice for the whole episode."""

    def __init__(self, experts, success_weights, quality_weights, utility_tradeoff):
        self.experts = experts
        self.success_weights = success_weights
        self.quality_weights = quality_weights
        self.utility_tradeoff = float(utility_tradeoff)
        if (
            len(experts) < 2 or self.success_weights.shape != (len(FEATURES), len(experts))
            or self.quality_weights.shape != self.success_weights.shape
            or not np.isfinite(self.success_weights).all() or not np.isfinite(self.quality_weights).all()
            or not 0.0 <= self.utility_tradeoff <= 1.0
        ):
            raise ValueError("Invalid ensemble coefficients")
        self.last_context = None
        self.choice = None

    def bind(self, env):
        self.env = env
        for expert in self.experts:
            expert.bind(env)
        self.last_context = None
        return self

    def select(self, context):
        inputs = features(context)
        probability = sigmoid(inputs @ self.success_weights)
        quality = inputs @ self.quality_weights
        return np.argmax(ranking(probability, quality, self.utility_tradeoff), axis=-1)

    def predict(self, observation):
        context = np.asarray(observation[1:5])
        if not np.array_equal(context, self.last_context):
            self.choice = int(self.select(context))
            self.last_context = context.copy()
        selected = self.experts[self.choice]
        command = selected.predict(observation)
        self.last_control_info = dict(selected.last_control_info, ee_policy_expert=self.choice)
        return command

    def save(self, destination):
        archive = {
            "format": FORMAT, "success_weights": self.success_weights, "quality_weights": self.quality_weights,
            "utility_tradeoff": self.utility_tradeoff, "expert_count": len(self.experts),
        }
        for index, expert in enumerate(self.experts):
            for name in ("contexts", "trajectories", "pose_frames", "offsets", "bandwidth", "servo_profile"):
                archive[f"expert_{index}_{name}"] = getattr(expert, name)
        with Path(destination).open("xb") as stream:
            np.savez_compressed(stream, **archive)


def load_ensemble(path, env=None):
    with np.load(path, allow_pickle=False) as archive:
        if archive["format"].item() != FORMAT:
            raise ValueError("Unknown contextual actor archive")
        experts = [
            EEPolicy(**{name: archive[f"expert_{index}_{name}"] for name in (
                "contexts", "trajectories", "pose_frames", "offsets", "bandwidth", "servo_profile",
            )})
            for index in range(int(archive["expert_count"]))
        ]
        model = Ensemble(experts, *[archive[name] for name in (
            "success_weights", "quality_weights", "utility_tradeoff",
        )])
    return model.bind(env) if env is not None else model


def expert_for_policy_servo(path):
    expert = load_ee_policy(path)
    if expert.servo_profile is None:
        # All-zero actor-supplied fractions are identical to zero-order hold.
        expert = expert.with_servo_profile(np.zeros(len(expert.pose_frames)))
    return expert


def initialize(paths, ensemble=False):
    global ENV, ACTORS
    ENV = AdvancedEnv(servo_mode="policy")
    if ensemble:
        ACTORS = [load_ensemble(paths[0], ENV)]
    else:
        ACTORS = [expert_for_policy_servo(path).bind(ENV) for path in paths]


def rollout(job):
    index, seed = job
    actor = ACTORS[index]
    row = run_episode(ENV, actor, seed)
    row["expert"] = actor.choice if isinstance(actor, Ensemble) else index
    return row


def utility(row):
    error = min(float(row["final_xy_error_mm"]), 12.5) / 12.5
    jitter = min(float(row["carry_ee_rms_mm"] or 5.0), 5.0) / 5.0
    raw_return = np.clip(float(row["total_reward"]) / 17.0, -1.0, 1.0)
    return float(0.6 * raw_return - 0.25 * error - 0.15 * jitter)


def summarize(rows):
    succeeded = [row for row in rows if row["success"]]
    carry = [row["carry_ee_rms_mm"] for row in rows if row["carry_ee_rms_mm"] is not None]
    return {
        "episodes": len(rows), "successes": len(succeeded),
        "mean_return": mean(row["total_reward"] for row in rows),
        "mean_success_xy_mm": mean(row["final_xy_error_mm"] for row in succeeded) if succeeded else None,
        "median_carry_rms_mm": median(carry) if carry else None,
        "selection_counts": np.bincount([row["expert"] for row in rows], minlength=len(EXPERTS)).tolist(),
    }


def train(rows):
    grouped = np.asarray(rows, dtype=object).reshape(len(TRAIN_SEEDS), len(EXPERTS))
    contexts = []
    for index, row in enumerate(grouped):
        x, y, angle = (row[0][key] for key in ("initial_x_m", "initial_y_m", "initial_yaw_rad"))
        for entry in row:
            if (entry["seed"], entry["initial_x_m"], entry["initial_y_m"], entry["initial_yaw_rad"]) != (
                TRAIN_SEEDS[index], x, y, angle,
            ):
                raise ValueError("Training rollouts across experts must use the same starting poses")
        contexts.append((x, y, np.sin(4 * angle), np.cos(4 * angle)))
    inputs = features(contexts)
    outcomes = np.asarray([[float(entry["success"]) for entry in row] for row in grouped])
    utilities = np.asarray([[utility(entry) for entry in row] for row in grouped])
    attempts = []
    for penalty in PENALTIES:
        success_out = np.empty_like(outcomes)
        quality_out = np.empty_like(utilities)
        for holdout in range(len(TRAIN_SEEDS)):
            included = np.arange(len(TRAIN_SEEDS)) != holdout
            success, quality = fit(inputs[included], outcomes[included], utilities[included], penalty)
            success_out[holdout] = sigmoid(inputs[holdout] @ success)
            quality_out[holdout] = inputs[holdout] @ quality
        for tradeoff in QUALITY_WEIGHTS:
            selected = np.argmax(ranking(success_out, quality_out, tradeoff), axis=1)
            chosen = [grouped[index, expert] for index, expert in enumerate(selected)]
            attempts.append({
                **summarize(chosen), "regularization": penalty, "tradeoff": tradeoff,
                "selected_experts": selected.tolist(), "mean_utility": mean(utility(row) for row in chosen),
            })
    best = max(attempts, key=lambda row: (row["successes"], row["mean_utility"], row["regularization"]))
    weights, quality = fit(inputs, outcomes, utilities, best["regularization"])
    report = {
        "all_leave_one_out": attempts, "selected": best,
        "individual_experts": [summarize(grouped[:, index].tolist()) for index in range(len(EXPERTS))],
        "oracle_successes": int(np.any(outcomes > 0, axis=1).sum()),
    }
    return weights, quality, best["tradeoff"], report


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(2, 3), default=3)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True)
    snapshots = out / "source"
    snapshots.mkdir()
    for name in ("contextual_ensemble.py", "ee_policy.py", "env.py", "control.py",
                 "motion_metrics.py", "observation.py", "success.py", "reward.py"):
        shutil.copy2(Path(__file__).with_name(name), snapshots / name)
    experts = [out / f"expert_{index}.npz" for index in range(len(EXPERTS))]
    for source, destination in zip(EXPERTS, experts, strict=True):
        shutil.copy2(source, destination)
    write(out / "configuration.json", {
        "features": FEATURES, "experts": [{"source": src, "sha256": digest(p)} for src, p in zip(EXPERTS, experts)],
        "training_seeds": TRAIN_SEEDS, "development_seeds": DEVELOPMENT_SEEDS,
        "penalties": PENALTIES, "quality_weights": QUALITY_WEIGHTS,
        "source_hashes": {p.name: digest(p) for p in snapshots.iterdir()},
        "servo": "policy",
    })
    jobs = [(expert, seed) for seed in TRAIN_SEEDS for expert in range(len(EXPERTS))]
    rows = []
    with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=(experts,)) as pool:
        with (out / "training.jsonl").open("x", encoding="utf-8") as stream:
            for row in pool.map(rollout, jobs):
                rows.append(row)
                print(json.dumps(row), file=stream, flush=True)
                if len(rows) % 18 == 0:
                    print("Collected", len(rows), "of", len(jobs), "episodes", flush=True)
    weights, quality, tradeoff, report = train(rows)
    write(out / "leave_one_out.json", report)
    model = out / "policy.npz"
    Ensemble([expert_for_policy_servo(path) for path in experts], weights, quality, tradeoff).save(model)
    print("Leave one out", report["selected"], "oracle", report["oracle_successes"], flush=True)

    with ProcessPoolExecutor(args.jobs, initializer=initialize, initargs=([model], True)) as pool:
        rows = list(pool.map(rollout, [(0, seed) for seed in DEVELOPMENT_SEEDS]))
    write(out / "development.json", {**summarize(rows), "policy_sha256": digest(model), "rows": rows})
    print("Development", summarize(rows), flush=True)


if __name__ == "__main__":
    main()
