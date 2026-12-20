"""Check SAC updates in the unmodified task before full candidate training."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC

from .env import AdvancedEnv
from .train import EASY_POSE, EASY_SEED, log, simulate


class Policy:
    def __init__(self, model):
        self.model = model

    def predict(self, observation):
        return self.model.predict(observation, deterministic=True)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=384)
    args = parser.parse_args()
    if args.steps <= 64:
        parser.error("Use more than 64 timesteps so gradient updates occur")
    args.output.mkdir(parents=True)
    torch.set_num_threads(1)
    env = AdvancedEnv()
    try:
        parameters = {
            "seed": 42000, "learning_starts": 64, "policy_kwargs": {"net_arch": [64, 64]},
            "gradient_steps": 1, "train_freq": 4, "buffer_size": 10000, "batch_size": 64,
            "gamma": 0.995, "learning_rate": 0.0003, "device": "cpu",
        }
        model = SAC("MlpPolicy", env, **parameters)
        old = torch.cat([p.detach().flatten() for p in model.actor.parameters()])
        started = time.perf_counter()
        model.learn(args.steps)
        elapsed = time.perf_counter() - started
        updated = torch.cat([p.detach().flatten() for p in model.actor.parameters()])
        model_path = args.output / "policy.zip"
        model.save(model_path)
        log(args.output / "training.jsonl", {
            "algorithm": "SAC full-range smoke", "parameters": parameters,
            "steps": model.num_timesteps, "elapsed_s": elapsed,
            "steps_per_second": model.num_timesteps / elapsed,
            "actor_update_norm": float(torch.norm(updated - old)),
            "gradient_updates": model._n_updates,
            "policy_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        })
        reloaded = Policy(SAC.load(model_path, device="cpu"))
        initial, _ = env.reset(seed=EASY_SEED, options={"cube_pose": EASY_POSE})
        np.testing.assert_array_equal(Policy(model).predict(initial), reloaded.predict(initial))
        log(args.output / "training.jsonl", {
            "reloaded_action": reloaded.predict(initial).tolist(),
            "easy_pose": simulate(env, reloaded, EASY_SEED, {"cube_pose": EASY_POSE}),
        })
    finally:
        env.close()


if __name__ == "__main__":
    main()
