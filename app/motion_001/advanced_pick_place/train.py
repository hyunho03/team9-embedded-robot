"""Fit a direct actor from physical demonstrations and optimize episode return."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .env import AdvancedEnv
from .policy import AlignedPolicy, CONTEXT_SCALE, Policy, context_kernel, load_policy
from .teacher import collect_episode


DEVELOPMENT_SEEDS = tuple(range(41000, 41020))
DEMO_FIRST_SEED = 42000
SEARCH_SEEDS = tuple(range(43000, 43006))
EASY_SEED = 44000
EASY_POSE = (0.30, 0.0, 0.0)


def log(path, entry):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(json.dumps(entry, ensure_ascii=False), flush=True)


def simulate(env, policy, seed, options=None):
    observation, start = env.reset(seed=seed, options=options)
    score = 0.0
    steps = 0
    events = Counter()
    term_returns = Counter()
    began = time.perf_counter()
    while True:
        action = policy.predict(observation)
        observation, reward, terminated, truncated, info = env.step(action)
        score += reward
        steps += 1
        events.update(info["events"])
        term_returns.update(info["reward_terms"])
        if terminated or truncated:
            break
    return {
        "seed": seed, "initial_pose": start["initial_cube_pose"], "steps": steps,
        "wall_seconds": time.perf_counter() - began,
        "elapsed_s": float(env.last_sample["sim_time"]), "return": float(score),
        "success": bool(info["success"]), "reason": info["reason"],
        "phase": info["phase"], "hold_s": float(info["hold_time"]),
        "events": dict(events), "reward_terms": dict(term_returns),
    }


def collect_demonstrations(env, run, steps):
    archives = run / "demonstrations"
    archives.mkdir()
    for seed in range(DEMO_FIRST_SEED, DEMO_FIRST_SEED + steps):
        started = time.perf_counter()
        trace, result = collect_episode(env, seed)
        log(run / "teacher.jsonl", {
            **result, "wall_seconds": time.perf_counter() - started,
        })
        if len(trace["actions"]):
            np.savez_compressed(archives / f"{seed}.npz", **trace, outcome=json.dumps(result))
    return archives


def load_demonstrations(archives):
    cases = []
    for path in sorted(archives.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            outcome = json.loads(data["outcome"].item())
            if outcome["seed"] not in range(DEMO_FIRST_SEED, DEMO_FIRST_SEED + 1000):
                raise ValueError(f"Training/demo seed outside its reserved split in {path}")
            observations = data["observations"]
            actions = data["expert_actions"]
            if (
                observations.ndim != 2 or observations.shape[1] < 5
                or actions.shape != (len(observations), 7) or len(observations) == 0
                or not np.isfinite(observations).all() or not np.isfinite(actions).all()
            ):
                raise ValueError(f"Incompatible action or observation contract in {path}")
            cases.append((outcome, observations, actions, data["segment"], data["next_observations"]))
    if not cases:
        raise RuntimeError(f"No training demonstrations in {archives}")
    return cases


def fit_actor(archives, dt, scale):
    cases = load_demonstrations(archives)

    successful = [case for case in cases if case[0]["success"]]
    ranked = sorted(cases, key=lambda case: case[0]["return"], reverse=True)
    selected = successful or ranked[:max(1, len(ranked) // 4)]
    knots = dt * np.arange(round(30.0 / dt) + 1)
    centers = np.stack([observations[0, 1:5] for _, observations, *_ in selected])
    trajectories = np.stack([
        np.stack([
            np.interp(knots, observations[:, 0], actions[:, channel]) for channel in range(7)
        ], axis=1)
        for _, observations, actions, *_ in selected
    ])
    bias = np.mean(trajectories, axis=0)
    kernel = context_kernel(centers, centers, scale)
    kernel.flat[:: len(centers) + 1] += 0.015
    coefficients = np.linalg.solve(kernel, (trajectories - bias).reshape(len(centers), -1))
    actor = Policy(centers, knots, coefficients.reshape(trajectories.shape), bias, np.zeros_like(bias), scale)
    stats = {
        "demonstrations": len(cases), "successful_demonstrations": len(successful),
        "selected_demos": len(selected), "imitation_transitions": sum(len(case[2]) for case in selected),
        "imitation_update_norm": float(np.linalg.norm(coefficients) + np.linalg.norm(bias)),
    }
    return actor, stats


def fit_aligned_actor(archives, env, scale):
    cases = load_demonstrations(archives)
    training_segments = ("approach", "descend", "close", "lift", "carry", "lower", "withdraw", "hold")
    samples = 65
    aligned = []
    low, high = env.joint_ranges.T
    for outcome, observations, actions, segments, next_observations in cases:
        if (
            not outcome["success"] or outcome["attempts"]
            or tuple(segments[np.r_[True, segments[1:] != segments[:-1]]]) != training_segments
        ):
            continue
        initial = observations[0]
        yaw = np.arctan2(initial[3], initial[4]) / 4.0
        center = (initial[1], initial[2], yaw)
        grasp = actions[np.flatnonzero(segments == "close")[0]]
        wrist_roll = low[4] + 0.5 * (grasp[4] + 1.0) * (high[4] - low[4])
        label = int(np.rint((wrist_roll - yaw) / (np.pi / 2)))
        # Supervise actual bounded commands. During a teacher wait, the original
        # zero speed can stall extrapolated commands even when the target is valid.
        targets = 2.0 * (next_observations[:, 17:23] - low) / (high - low) - 1.0
        rates = np.full((len(targets), 1), 0.9)
        command_trace = np.c_[targets, rates]
        curves = []
        lengths = []
        for phase in training_segments:
            moves = command_trace[segments == phase]
            lengths.append(len(moves))
            times = np.linspace(0.0, len(moves) - 1, samples)
            curves.append(np.stack([
                np.interp(times, np.arange(len(moves)), channel) for channel in moves.T
            ], axis=1))
        aligned.append((center, label, lengths, curves))
    if not aligned:
        raise RuntimeError("Phase alignment requires at least one successful first-attempt demonstration")
    centers, labels, lengths, curves = (np.asarray(rows) for rows in zip(*aligned, strict=True))
    offsets = np.zeros((round(30.0 / env.control_dt) + 1, 7))
    context_scale = np.array([0.018, 0.026, 0.32]) * scale
    model = AlignedPolicy(centers, labels, lengths, curves, offsets, context_scale, env.control_dt)
    return model, {
        "demonstrations": len(cases), "selected_first_attempt_successes": len(aligned),
        "imitation_transitions": int(lengths.sum()),
        "imitation_update_norm": float(np.linalg.norm(curves)),
        "trajectory_modes": dict(Counter(map(int, labels))),
    }


def optimize(env, actor, iterations, population, search_seeds, run, rng, noise_scale, warm_start=False):
    """Cross-entropy policy search, using complete physics episodes as rewards."""
    exploration_times = np.linspace(0.0, 30.0, 16)
    sample_shape = (len(exploration_times), 7)
    mean = np.zeros(sample_shape)
    spread = np.broadcast_to([0.009, 0.009, 0.009, 0.009, 0.015, 0.025, 0.12], sample_shape) * noise_scale

    def candidate(amplitudes):
        correction = np.stack([
            np.interp(actor.knots, exploration_times, channel) for channel in amplitudes.T
        ], axis=1)
        return actor.with_correction(actor.correction + correction)

    def score(policy, index, iteration):
        rows = [simulate(env, policy, seed) for seed in search_seeds]
        fitness = float(np.mean([row["return"] for row in rows]))
        log(run / "search.jsonl", {
            "iteration": iteration, "member": index, "fitness": fitness,
            "successes": sum(row["success"] for row in rows), "trials": rows,
        })
        return fitness

    best = mean.copy()
    best_fitness = score(actor, 0, -1)
    updates = 0
    for iteration in range(iterations):
        amplitudes = [best, *rng.normal(mean, spread, size=(population - 1, *sample_shape))]
        fitnesses = [score(candidate(params), index, iteration) for index, params in enumerate(amplitudes)]
        rank = np.argsort(fitnesses)[::-1]
        if fitnesses[rank[0]] > best_fitness:
            best_fitness = fitnesses[rank[0]]
            best = amplitudes[rank[0]].copy()
            updates += 1
        elite = np.stack([amplitudes[index] for index in rank[:max(2, population // 3)]])
        mean = 0.25 * mean + 0.75 * np.mean(elite, axis=0)
        spread = np.maximum(0.40 * spread + 0.60 * np.std(elite, axis=0), 0.001)
        candidate(best).save(run / f"search_{iteration:02d}.npz")
    proposal = candidate(best if updates else mean)
    if not updates:
        mean_fitness = score(proposal, 0, iterations)
        log(run / "training.jsonl", {"elite_mean_fitness": mean_fitness})
    return proposal, {
        "reward_iterations": iterations,
        "best_reward_updates": updates,
        "reward_update_norm": float(np.linalg.norm(proposal.correction - actor.correction)),
        "warm_start": warm_start,
    }


def evaluate_development(env, policy, run, tag, seeds):
    rows = []
    for seed in seeds:
        row = simulate(env, policy, seed)
        rows.append(row)
        log(run / f"development_{tag}.jsonl", row)
    return {
        "successes": sum(row["success"] for row in rows),
        "episodes": len(rows),
        "return": float(np.mean([row["return"] for row in rows])),
    }


def snapshot_source(run):
    src = Path(__file__).resolve().parent
    target = run / "source"
    target.mkdir()
    for path in src.glob("*.py"):
        shutil.copy2(path, target)
    shutil.copytree(src / "models", target / "models")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("advanced_pick_place/runs"))
    parser.add_argument("--demo-attempts", type=int, default=128)
    parser.add_argument("--demonstrations", type=Path)
    parser.add_argument("--resume-policy", type=Path)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--reward-iterations", type=int, default=4,
                        help="Use zero only to build an imitation initialization.")
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--development-count", type=int, default=len(DEVELOPMENT_SEEDS))
    parser.add_argument("--search-count", type=int, default=len(SEARCH_SEEDS))
    parser.add_argument("--context-scale", type=float, default=1.0)
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--aligned", action="store_true")
    args = parser.parse_args()
    if (
        Path(args.run_id).name != args.run_id or args.run_id in (".", "..")
        or not 1 <= args.demo_attempts <= 1000 or args.reward_iterations < 0
        or args.population < 3 or not 1 <= args.development_count <= len(DEVELOPMENT_SEEDS)
        or not 1 <= args.search_count <= len(SEARCH_SEEDS) or not np.isfinite(args.context_scale)
        or args.context_scale <= 0.0 or (args.demonstrations and args.resume_policy)
        or not np.isfinite(args.noise_scale) or args.noise_scale <= 0.0
    ):
        parser.error("Invalid run name, seed count, search budget, or initial model arguments")
    run = args.output_root / args.run_id
    run.mkdir(parents=True)
    env = AdvancedEnv()
    try:
        dev_seeds = DEVELOPMENT_SEEDS[:args.development_count]
        search_seeds = SEARCH_SEEDS[:args.search_count]
        configuration = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
        if args.resume_policy:
            algorithm = "resumed actor with cross-entropy reward search"
        elif args.aligned:
            algorithm = "aligned contextual regression and cross-entropy reward search"
        else:
            algorithm = "trajectory kernel ridge and cross-entropy reward search"
        log(run / "training.jsonl", {
            "algorithm": algorithm,
            "arguments": configuration, "development_seeds": dev_seeds,
            "search_seeds": search_seeds, "demonstration_first_seed": DEMO_FIRST_SEED,
            "easy_seed": EASY_SEED, "easy_pose": EASY_POSE,
        })
        snapshot_source(run)
        fitting_start = time.perf_counter()
        if args.resume_policy:
            actor, fit_stats = load_policy(args.resume_policy), {}
        else:
            archives = args.demonstrations or collect_demonstrations(env, run, args.demo_attempts)
            if args.aligned:
                actor, fit_stats = fit_aligned_actor(archives, env, args.context_scale)
            else:
                actor, fit_stats = fit_actor(archives, env.control_dt, CONTEXT_SCALE * args.context_scale)
        actor.save(run / "imitation.npz")
        log(run / "training.jsonl", {**fit_stats, "elapsed_fit_seconds": time.perf_counter() - fitting_start})
        actor = load_policy(run / "imitation.npz")
        log(run / "training.jsonl", {
            "easy_pose_imitation": simulate(env, actor, EASY_SEED, {"cube_pose": EASY_POSE}),
        })
        initial_dev = evaluate_development(env, actor, run, "imitation", dev_seeds)
        if not args.reward_iterations:
            log(run / "training.jsonl", {
                "imitation_development": initial_dev, "reward_iterations": 0,
                "imitation_sha256": hashlib.sha256((run / "imitation.npz").read_bytes()).hexdigest(),
            })
            return
        policy, search_stats = optimize(
            env, actor, args.reward_iterations, args.population, search_seeds, run,
            np.random.default_rng(args.seed), args.noise_scale, warm_start=bool(args.resume_policy),
        )
        policy.save(run / "policy.npz")
        policy = load_policy(run / "policy.npz")
        refined_dev = evaluate_development(env, policy, run, "reward_optimized", dev_seeds)
        log(run / "training.jsonl", {
            "imitation_development": initial_dev, "reward_development": refined_dev, **search_stats,
            "policy_sha256": hashlib.sha256((run / "policy.npz").read_bytes()).hexdigest(),
        })
    finally:
        env.close()


if __name__ == "__main__":
    main()
