"""Fit feedback gains using common-seed full physical episode rewards."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import mujoco
import numpy as np

from .aligned import rollout
from .env import AdvancedEnv
from .feedback_policy import BASE_FIELDS, EXTENDED_GAIN_NAMES, FORMAT, GAIN_NAMES, FeedbackPolicy


ENV = BASE = None
DEV = tuple(range(41000, 41020))
TRAIN_BATCHES = ((45105, 45106, 45107, 45108, 45109), (44500, 44501, 45100, 45102, 45103))


def setup(path):
    global ENV, BASE
    ENV = AdvancedEnv()
    with np.load(path, allow_pickle=False) as archive:
        BASE = {key: archive[key] for key in BASE_FIELDS}


def episode(job):
    gains, seed = job
    return rollout(FeedbackPolicy(gains, model=ENV.model, **BASE), ENV, seed)


def audit(path, seed, out):
    setup(path)
    actor = FeedbackPolicy(np.zeros(4), model=ENV.model, **BASE)
    observation, _ = ENV.reset(seed=seed)
    data = mujoco.MjData(ENV.model)
    while True:
        observation, reward, done, trunc, info = ENV.step(actor.predict(observation))
        if 6.5 <= ENV.elapsed <= 13.0:
            data.qpos[:] = ENV.data.qpos
            data.qvel[:] = ENV.data.qvel
            data.ctrl[:] = ENV.data.ctrl
            data.qacc_warmstart[:] = ENV.data.qacc_warmstart
            mujoco.mj_forward(ENV.model, data)
            forces = dict(floor=0.0, fixed=0.0, moving=0.0, other=0.0)
            for i, contact in enumerate(data.contact):
                pair = {int(contact.geom1), int(contact.geom2)}
                if ENV._cube_geom_id not in pair:
                    continue
                other, = pair - {ENV._cube_geom_id}
                group = ("floor" if other == ENV._floor_geom_id else
                         "fixed" if other in ENV._fixed_geoms else
                         "moving" if other in ENV._moving_geoms else "other")
                local_force = np.zeros(6)
                mujoco.mj_contactForce(ENV.model, data, i, local_force)
                forces[group] += float(local_force[0])
            s = ENV.last_sample
            height = s["cube_pos"][2] - ENV.surface_z - ENV.cube_half_size * np.abs(s["cube_rot"][2]).sum()
            tilt = np.rad2deg(np.arccos(np.clip(np.abs(s["cube_rot"][2]).max(), 0, 1)))
            row = dict(time=ENV.elapsed, cube=s["cube_pos"].tolist(), bottom_m=float(height),
                       tilt_deg=float(tilt), forces_normal_N=forces, events=info["events"],
                       released=bool(s["released"]), phase=info["phase"])
            print(json.dumps(row), file=out, flush=True)
        if done or trunc:
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--rounds", type=int, choices=(1, 2), default=1)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--audit", type=int)
    args = parser.parse_args()
    if args.audit:
        with args.output.open("x") as stream:
            audit(args.base, args.audit, stream)
        return

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    source = out / "source"
    source.mkdir()
    for file in Path(__file__).resolve().parent.glob("*.py"):
        shutil.copy2(file, source / file.name)
    shutil.copy2(args.base, out / "parent.npz")
    with np.load(out / "parent.npz", allow_pickle=False) as archive:
        base = {key: archive[key] for key in BASE_FIELDS}
    search_options = [
        (0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.65),
        (0.45, 0.0, 0.20, 0.65),
        (0.70, 0.35, 0.60, 0.65),
        (0.25, 0.30, 0.40, 0.45),
    ]
    gain_names = GAIN_NAMES
    train_batches = TRAIN_BATCHES
    noise_scale = [.2, .15, .15, .18]
    gain_low, gain_high = [0.0] * 4, [1.3] * 4
    if args.extended:
        gain_names = EXTENDED_GAIN_NAMES
        train_batches = ((45105, 45108, 45109, 44500), (45100, 45102, 45107, 44501))
        search_options = [
            (0.0, 0.0, 0.0, 0.0, 1.4, 0.0, 0.0, 0.0),
            (1.0, 0.9, 0.7, 0.2, 1.8, 0.0, 0.0, -0.12),
            (1.0, 0.9, 0.7, 0.2, 1.8, 5.0, 0.0, -0.12),
            (0.6, 0.6, 0.9, 0.3, 1.5, 0.0, 0.015, -0.17),
            (0.0, 0.0, 0.25, 0.5, 1.3, 0.0, -0.008, -0.17),
        ]
        noise_scale += [.2, 1.5, .006, .05]
        gain_low += [.4, 0.0, -.03, -.35]
        gain_high += [2.4, 7.0, .03, .35]
    config = dict(gain_names=gain_names, initial_population=search_options,
                  training_seeds=train_batches[:args.rounds], development_seeds=DEV,
                  rounds=args.rounds, workers=args.workers, reward="undiscounted environment reward",
                  parent_sha256=sha256((out / "parent.npz").read_bytes()).hexdigest())
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    start = time.monotonic()
    rng = np.random.default_rng(77420)
    with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(out / "parent.npz",)) as pool:
        with (out / "search.jsonl").open("x") as log:
            for round_index, batch in enumerate(train_batches[:args.rounds]):
                scores = []
                for gains in search_options:
                    rows = list(pool.map(episode, [(gains, seed) for seed in batch]))
                    score = float(np.mean([row["return_sum"] for row in rows]))
                    scores.append(score)
                    record = dict(round=round_index, gains=list(gains), reward=score, episodes=rows)
                    print(json.dumps(record), file=log, flush=True)
                    print("candidate", round_index, gains, score, flush=True)
                best = np.asarray(search_options[int(np.argmax(scores))])
                np.savez_compressed(out / f"round_{round_index}.npz", format=FORMAT, gains=best, **base)
                search_options = [best, *[np.clip(best + noise, gain_low, gain_high)
                                          for noise in rng.normal(size=(4, len(best))) * noise_scale]]
        policy = out / "policy.npz"
        np.savez_compressed(policy, format=FORMAT, gains=best, **base)
        rows = []
        with (out / "development.jsonl").open("x") as log:
            for row in pool.map(episode, [(best, seed) for seed in DEV]):
                rows.append(row)
                print(json.dumps(row), file=log, flush=True)
        summary = dict(successes=sum(row["success"] for row in rows), count=len(rows), episodes=rows,
                       gains=best.tolist(), sha256=sha256(policy.read_bytes()).hexdigest(),
                       wall_s=time.monotonic() - start)
        (out / "development.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("development", summary["successes"], len(rows), flush=True)


if __name__ == "__main__":
    main()
