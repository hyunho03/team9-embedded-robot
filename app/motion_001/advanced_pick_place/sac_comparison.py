"""Compare equal-budget SAC training with full and expanding reset ranges."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from .env import AdvancedEnv
from .evaluate import Episode
from .sac_smoke import Policy
from .train import DEVELOPMENT_SEEDS, EASY_POSE, log


TRAINING_SEED = 45100
TRAINING_PARAMETERS = {
    "seed": TRAINING_SEED, "learning_starts": 64, "policy_kwargs": {"net_arch": [64, 64]},
    "gradient_steps": 1, "train_freq": 4, "buffer_size": 10000, "batch_size": 64,
    "gamma": 0.995, "learning_rate": 0.0003, "device": "cpu",
}


class TrainingEnvironment(AdvancedEnv):
    def __init__(self, steps, curriculum):
        super().__init__()
        self.curriculum = curriculum
        self.budget = steps
        self.steps = 0
        self.last_scale = 1.0
        self.episode_number = 0

    def reset(self, *, seed=None, options=None):
        seed = TRAINING_SEED + self.episode_number if seed is None else seed
        self.episode_number += 1
        observation, info = super().reset(seed=seed, options=options)
        if self.curriculum:
            progress = self.steps / self.budget
            self.last_scale = 0.0 if progress < 0.2 else 0.5 if progress < 0.5 else 1.0
            fixed = np.asarray(EASY_POSE)
            pose = fixed + self.last_scale * (np.asarray(info["initial_cube_pose"]) - fixed)
            if self.last_scale < 1.0:
                return super().reset(seed=seed, options={"cube_pose": pose})
        return observation, info

    def step(self, action):
        transition = super().step(action)
        self.steps += 1
        return transition


class Curves(BaseCallback):
    def __init__(self, env, output):
        super().__init__()
        self.env = env
        self.output = output
        self.return_so_far = 0.0
        self.events = Counter()
        self.terms = Counter()
        self.initial_pose = list(env.last_info["initial_cube_pose"]) if env.last_info else None
        self.steps = 0

    def _on_step(self):
        self.return_so_far += float(self.locals["rewards"][0])
        self.steps += 1
        info = self.locals["infos"][0]
        self.events.update(info["events"])
        self.terms.update(info["reward_terms"])
        if self.locals["dones"][0]:
            log(self.output, {
                "train_steps": self.num_timesteps, "episode_steps": self.steps,
                "return": self.return_so_far, "initial_pose": info["initial_cube_pose"],
                "success": bool(info["success"]), "reason": info["reason"],
                "events": dict(self.events), "reward_terms": dict(self.terms),
            })
            self.return_so_far = 0.0
            self.steps = 0
            self.events.clear()
            self.terms.clear()
        return True


def actor_weights(model):
    return torch.cat([parameter.detach().flatten() for parameter in model.actor.parameters()])


def train_variant(run, budget, curriculum):
    run.mkdir()
    env = TrainingEnvironment(budget, curriculum)
    try:
        model = SAC("MlpPolicy", env, **TRAINING_PARAMETERS)
        original = actor_weights(model)
        started = time.perf_counter()
        model.learn(budget, callback=Curves(env, run / "episodes.jsonl"))
        elapsed = time.perf_counter() - started
        weights = model.actor.state_dict()
        np.savez_compressed(run / "actor_weights.npz", **{
            name: tensor.detach().cpu().numpy() for name, tensor in weights.items()
        })
        artifact = run / "policy.zip"
        model.save(artifact)
        stats = {
            "variant": run.name, "timesteps": int(model.num_timesteps), "episode_resets": env.episode_number,
            "gradient_updates": int(model._n_updates), "steps_per_second": model.num_timesteps / elapsed,
            "initial_actor_sha256": hashlib.sha256(original.numpy().tobytes()).hexdigest(),
            "actor_update_norm": float(torch.norm(actor_weights(model) - original)),
            "policy_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "reset_ranges": [0.0, 0.5, 1.0] if curriculum else [1.0, 1.0, 1.0],
        }
        log(run / "training.jsonl", stats)
        return stats
    finally:
        env.close()


def development(run, stats, scenario_seeds, record):
    env = AdvancedEnv()
    try:
        actor = Policy(SAC.load(run / "policy.zip", device="cpu"))
        rows = []
        for seed in scenario_seeds:
            episode = Episode(env, actor, seed)
            with gzip.open(run / f"seed_{seed}_actuator.jsonl.gz", "wt", encoding="utf-8") as trace:
                trace.write(json.dumps(episode.state()) + "\n")
                while not episode.done:
                    trace.write(json.dumps(episode.step()) + "\n")
            row = episode.outcome()
            rows.append(row)
            log(run / "development.jsonl", row)

        if record:
            record_development(env, actor, run, stats, scenario_seeds[0], rows[0])
        return {"successes": sum(row["success"] for row in rows), "episodes": len(rows)}
    finally:
        env.close()


def record_development(env, actor, run, stats, seed, reference):
    from .record import Video
    from .rendering import Scene

    episode = Episode(env, actor, seed)
    scene = Scene(env)
    manifest = {
        "release_id": run.name, "policy_sha256": stats["policy_sha256"],
        "action": "absolute joint targets and rate", "observation": "simulator state",
    }
    try:
        with Video(run / f"seed_{seed}.mp4", env.metadata["render_fps"] / 2) as video:
            video.append(scene.frame(manifest, 1, seed, episode.initial_pose, episode.info, "SAC DEVELOPMENT"))
            while not episode.done:
                episode.step()
                if episode.steps % 2 == 0 or episode.done:
                    video.append(scene.frame(manifest, 1, seed, episode.initial_pose, episode.info, "SAC DEVELOPMENT"))
        preview = video.verify(video.frames - 1)
        preview.save(run / f"seed_{seed}.jpg")
        if episode.outcome() != reference:
            raise RuntimeError("Recorded development replay diverged from its original rollout")
    finally:
        scene.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--development-count", type=int, default=3)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.steps < 384 or not 1 <= args.development_count <= len(DEVELOPMENT_SEEDS):
        parser.error("Require at least 384 steps and 1–20 development seeds")
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    seeds = DEVELOPMENT_SEEDS[:args.development_count]
    log(args.output / "comparison.jsonl", {
        "training_parameters": TRAINING_PARAMETERS, "budget_per_variant": args.steps,
        "development_seeds": seeds, "record_development": args.record,
        "curriculum_reset_step_thresholds": [0.2, 0.5],
    })
    results = {}
    for name, curriculum in (("full_range", False), ("curriculum", True)):
        run = args.output / name
        stats = train_variant(run, args.steps, curriculum)
        results[name] = stats
    baseline = results["full_range"]
    curriculum = results["curriculum"]
    if any(baseline[key] != curriculum[key] for key in ("timesteps", "gradient_updates", "initial_actor_sha256")):
        raise RuntimeError("Comparison variants used unequal budgets or actor initialization")
    for name in results:
        results[name]["development"] = development(args.output / name, results[name], seeds, args.record)
    log(args.output / "comparison.jsonl", {"results": results})


if __name__ == "__main__":
    main()
