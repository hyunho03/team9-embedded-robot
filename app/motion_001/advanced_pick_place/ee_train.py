"""Fit an EE actor from physical demonstrations and refine it with simulator return."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from .ee_policy import DURATION, EEPolicy, PoseKinematics
from .env import AdvancedEnv


def demonstration_inputs(env):
    """Recover successful, clean training-only pose labels and stage durations."""
    source = Path(__file__).resolve().parents[1] / "term_project/outputs/direct_demonstrations"
    selected_ranges = (range(30000, 35000),)
    forward = PoseKinematics(env)
    actions, contexts, sources = [], [], []
    for path in sorted(source.glob("direct_demo_*.npz")):
        with np.load(path, allow_pickle=False) as data:
            provenance = json.loads(data["provenance"].item())
            attempts = provenance["attempts"]
            if not all(any(row["seed"] in interval for interval in selected_ranges) for row in attempts):
                continue
            episode_ids, commands = data["episode_seeds"], data["actions"]
            for row in attempts:
                if not row["success"]:
                    continue
                command = commands[episode_ids == row["seed"]]
                # Active commands follow a rate change after each settle. Keep
                # the canonical approach/closure/lift/transport/place landmarks.
                starts = np.r_[0, np.where(np.abs(np.diff(command[:, 6])) > 0.04)[0] + 1]
                moves = starts[command[starts, 6] > -0.97]
                opening = np.flatnonzero((command[moves, 5] > -0.5) & (np.arange(len(moves)) > 4))
                if not len(opening):
                    continue
                index = opening[0]
                if index < 7 or index > 18 or np.min(command[moves[index:], 5]) < -0.57:
                    continue
                ids = moves[[0, 1, 3, 4, 5, index - 1, index]]
                labels = command[ids].copy()
                if labels[3, 5] > -0.55 or abs(labels[5, 0]) > 0.12:
                    continue
                ids[2] = moves[2]
                labels[2, 6] = command[ids[2], 6]
                low, high = env.joint_ranges.T
                targets = low + (labels[:, :6] + 1) * (high - low) / 2
                rate = (labels[:, 6] + 1) / 2
                seconds = np.diff(np.r_[ids, len(command)]) * env.control_dt
                seconds[-1] = 30.0
                pose = np.asarray([np.concatenate(forward.forward(angles[:5])) for angles in targets])
                actions.append(np.c_[pose, targets[:, 5], rate, seconds])
                contexts.append(row["initial_pose"])
            sources.append({"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    if not contexts:
        raise RuntimeError("No successful clean training-seed demonstrations in the workspace.")
    return np.asarray(contexts), np.asarray(actions), sources


def simulate(policy, env, seed, options=None):
    observation, _ = env.reset(seed=seed, options=options)
    policy.bind(env)
    total = 0.0
    while True:
        observation, reward, stopped, expired, info = env.step(policy.predict(observation))
        total += reward
        if stopped or expired:
            event_times = info.get("event_times", {})
            return dict(
                seed=seed, success=bool(info["success"]), reason=info["reason"], time=env.elapsed,
                reward=total, event_times=event_times, cube=env.last_sample["cube_pos"].tolist(),
            )


_env = None
_actor = None


def init_worker(actor):
    global _env, _actor
    _env = AdvancedEnv()
    _actor = actor


def try_parameters(job):
    seed, offsets = job
    return simulate(_actor.with_offsets(offsets), _env, seed)


def score(rows):
    return sum(
        row["reward"] + 0.4 * len(row["event_times"]) - 0.8 * ("drop" in row["event_times"])
        for row in rows
    ) / len(rows)


def improve(pool, actor, generations, seed, log):
    """Estimate successful pose/timing populations from real episodic reward."""
    rng = np.random.default_rng(seed)
    shape = actor.offsets.shape
    spread = np.zeros(shape)
    # Development failures already retain contact through transport. Explore
    # the learned carry, touchdown and release outputs around the BC fit.
    spread[4:, :3] = [0.0011, 0.0011, 0.0014]
    spread[4:6, 3:9] = 0.015
    spread[4:6, 9] = 0.009
    spread[4:6, 10] = 0.027
    spread[4:6, DURATION] = 0.28
    center = actor.offsets.copy()
    fixed = list(range(47000, 47006))
    for index in range(generations):
        perturb = rng.normal(size=(4, *shape)) * spread
        proposals = np.r_[center[None], center + perturb, center - perturb]
        rows = list(pool.map(try_parameters, ((case, proposal) for proposal in proposals for case in fixed)))
        partitions = [rows[i : i + len(fixed)] for i in range(0, len(rows), len(fixed))]
        values = np.asarray([score(part) for part in partitions])
        best = int(np.argmax(values))
        record = {
            "generation": index, "base_reward": values[0], "best_reward": values[best],
            "selected": best, "returns": values.tolist(), "rollouts": partitions,
        }
        print(json.dumps(record), file=log, flush=True)
        print(f"EE reward search generation {index}: selected {best}, score {values[best]:.5f}", flush=True)
        center = proposals[best]
        spread *= 0.9
    return center


def learn_touchdown_dwell(pool, actor, log):
    """Fit the setdown gate duration from contextual simulator return."""
    candidates = []
    for dwell in (0.0, 0.20, 0.40, 0.65, 0.90):
        offsets = actor.offsets.copy()
        offsets[-2, DURATION] += dwell
        candidates.append(offsets)
    seeds = list(range(47100, 47106))
    jobs = ((seed, candidate) for candidate in candidates for seed in seeds)
    rows = list(pool.map(try_parameters, jobs))
    partitions = [rows[i : i + len(seeds)] for i in range(0, len(rows), len(seeds))]
    scores = [score(rows) for rows in partitions]
    choice = int(np.argmax(scores))
    record = {
        "selected": choice, "dwell_offsets": [0.0, 0.20, 0.40, 0.65, 0.90],
        "successes": [sum(row["success"] for row in group) for group in partitions],
        "returns": scores, "rollouts": partitions,
    }
    print(json.dumps(record), file=log, flush=True)
    print(f"EE learned touchdown dwell {record['dwell_offsets'][choice]:.2f} s", flush=True)
    return candidates[choice]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    search = parser.add_mutually_exclusive_group()
    search.add_argument("--generation", type=int, default=0)
    search.add_argument("--touchdown-grid", action="store_true")
    parser.add_argument("--start", type=int, default=48000)
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    if args.start < 48000:
        parser.error("Hold out the 48000+ range from teacher and training search.")
    args.output.mkdir(exist_ok=False, parents=True)
    env = AdvancedEnv()
    env.reset(seed=35000)
    contexts, trajectories, sources = demonstration_inputs(env)
    env.close()
    pose_frames = [True, True, True, True, False, False, False]
    baseline = EEPolicy(contexts, trajectories, pose_frames, np.zeros(trajectories.shape[1:]),
                        np.array([0.016, 0.025, 0.28]))
    baseline.save(args.output / "imitation.npz")
    (args.output / "training.json").write_text(json.dumps({
        "examples": len(contexts), "sources": sources, "seed_range": [30000, 35000],
        "reward_search_seeds": list(range(47100, 47106) if args.touchdown_grid else range(47000, 47006)),
        "generations": args.generation, "touchdown_grid": args.touchdown_grid,
    }, indent=2), encoding="utf-8")
    candidates = {"imitation": baseline.offsets}
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=init_worker, initargs=(baseline,)) as pool:
        if args.generation or args.touchdown_grid:
            with (args.output / "updates.jsonl").open("x", encoding="utf-8") as log:
                if args.touchdown_grid:
                    offsets = learn_touchdown_dwell(pool, baseline, log)
                else:
                    offsets = improve(pool, baseline, args.generation, 709883, log)
            baseline.with_offsets(offsets).save(args.output / "rl.npz")
            candidates["rl"] = offsets
        with (args.output / "development.jsonl").open("x", encoding="utf-8") as stream:
            for name, offsets in candidates.items():
                jobs = ((seed, offsets) for seed in range(args.start, args.start + args.count))
                for row in pool.map(try_parameters, jobs):
                    payload = json.dumps({"candidate": name, **row})
                    print(payload, flush=True)
                    print(payload, file=stream, flush=True)


if __name__ == "__main__":
    main()
