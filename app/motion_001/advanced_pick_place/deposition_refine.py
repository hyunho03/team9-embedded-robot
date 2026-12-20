"""Refine a frozen split-opening actor's held descent with physical feedback."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

import numpy as np

from .deposition_train import preserve
from .ee_policy import DISTAL, DURATION, JAW, RATE, EEPolicy, load_ee_policy
from .env import AdvancedEnv
from .motion_metrics import run_episode
from .settling_train import DEV_SEEDS, compare, digest, ranking, write


TRAIN_SEEDS = tuple(range(52300, 52312))
BASELINE = (0.0,) * 12
# Held-hover z, held-hover time, seating x/y/z, seating pitch-axis
# correction, jaw and duration, seating interpolation, opening x/y and rate.
PROPOSALS = (
    BASELINE,
    (0.0045, 0.32, 0.0009, 0.0, -0.0006, 0.011, -0.005, 0.14, 0.15, 0.0004, 0.0, -0.012),
    (0.0055, 0.34, 0.0013, 0.0005, 0.0001, -0.015, -0.007, 0.15, 0.25, 0.0010, 0.0002, -0.015),
    (0.0040, 0.36, 0.0012, -0.0004, -0.0004, 0.020, -0.006, 0.12, 0.0, 0.0008, -0.0002, -0.008),
    (0.0050, 0.34, 0.0011, 0.0000, -0.0007, -0.010, -0.010, 0.20, 0.10, 0.0006, 0.0, -0.018),
    (0.0035, 0.26, 0.0016, 0.0002, -0.0003, 0.012, -0.004, 0.16, 0.30, 0.0007, 0.0001, -0.020),
)


def refined(parent, parameters):
    if not any(parameters):
        return parent
    (hover_height, hover_duration, x, y, z, pitch, jaw, dwell, interpolation,
     open_x, open_y, open_rate) = parameters
    # Closure, lift and carry targets retain their exact learned arrays.
    original = parent.trajectories
    offsets = parent.offsets
    seating = original[:, -3].copy()
    corrections = offsets[-3].copy()
    corrections[:3] += [x, y, z]
    corrections[DISTAL.stop - 1] += pitch
    corrections[JAW] += jaw
    corrections[DURATION] += dwell

    hover = seating.copy()
    hover_offsets = corrections.copy()
    hover_offsets[2] += hover_height
    hover[:, DURATION] = hover_duration
    hover_offsets[DURATION] = 0.0
    hover[:, RATE] = 0.26
    hover_offsets[RATE] = 0.0

    opening = offsets[-2].copy()
    opening[:2] += [open_x, open_y]
    opening[RATE] += open_rate
    trajectories = np.concatenate((original[:, :5], hover[:, None], seating[:, None], original[:, -2:]), axis=1)
    offsets = np.vstack((offsets[:5], hover_offsets, corrections, opening, offsets[-1]))
    profile = np.r_[parent.servo_profile[:5], 0.0, interpolation, parent.servo_profile[-2:]]
    return EEPolicy(
        parent.contexts, trajectories, [*parent.pose_frames[:5], False, False, False, False],
        offsets, parent.bandwidth, servo_profile=profile,
    )


_env = None
_parent = None
_actors = None


def init(parent):
    global _env, _parent, _actors
    _env, _parent, _actors = AdvancedEnv(servo_mode="policy"), load_ee_policy(parent), {}


def trial(argument):
    name, seed, parameters = argument
    key = tuple(parameters)
    if key not in _actors:
        _actors[key] = refined(_parent, parameters)
    row = run_episode(_env, _actors[key].bind(_env), seed)
    row["name"] = name
    row["final_center_error_mm"] = row["final_xy_error_mm"]
    start, end = row.get("stable_setdown_s"), row.get("release_s")
    row["stable_to_release_s"] = end - start if end is not None and start is not None else None
    return row


def archive(output, parent, ref):
    preserve(output, parent, ref)
    path = output / "configuration.json"
    record = json.loads(path.read_text())
    record.update(training_seeds=TRAIN_SEEDS, population=PROPOSALS,
                  parent_role="frozen previous split-opening development leader",
                  parent_policy_sha256=digest(parent))
    write(path, record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", required=True, type=Path)
    p.add_argument("--paired-reference", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--jobs", type=int, choices=(2, 3), default=2)
    args = p.parse_args()
    output = args.output
    archive(output, args.parent, args.paired_reference)
    parent = output / "stage1_input.npz"
    previous = [json.loads(line) for line in args.paired_reference.read_text().splitlines()]
    groups = {name: [row for row in previous if row["name"] == name] for name in ("baseline", "stage1")}
    if any(tuple(row["seed"] for row in rows) != DEV_SEEDS for rows in groups.values()):
        raise ValueError("Existing development comparison does not match development seed order.")
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=init, initargs=(parent,)) as pool:
        results = []
        with (output / "optimization.jsonl").open("x", encoding="utf-8") as log:
            for index, parameters in enumerate(PROPOSALS):
                rows = list(pool.map(trial, (("training", seed, parameters) for seed in TRAIN_SEEDS)))
                result = dict(index=index, parameters=parameters, **compare(rows), trials=rows)
                print(json.dumps(result), file=log, flush=True)
                print(f"Refinement {index}: {result['successes']}/{len(TRAIN_SEEDS)} score {result['score']:.4f}", flush=True)
                results.append(result)
        leaders = sorted(results[1:], key=ranking, reverse=True)[:2]
        actor = load_ee_policy(parent)
        with (output / "development.jsonl").open("x", encoding="utf-8") as log:
            for group in groups.values():
                for row in group:
                    print(json.dumps(row), file=log, flush=True)
            for index, candidate in enumerate(leaders, start=1):
                name = f"refinement_{index:02d}"
                parameters = candidate["parameters"]
                refined(actor, parameters).save(output / f"{name}.npz")
                write(output / f"{name}_servo.json", {"mode": "policy"})
                groups[name] = []
                for row in pool.map(trial, ((name, seed, parameters) for seed in DEV_SEEDS)):
                    groups[name].append(row)
                    print(json.dumps(row), file=log, flush=True)
                print(f"{name}: {sum(row['success'] for row in groups[name])}/{len(DEV_SEEDS)}", flush=True)
    scores = {name: dict(**compare(group), common20=compare(group[:20]), secondary10=compare(group[20:]))
              for name, group in groups.items()}
    selected = max((name for name in scores if name.startswith("refinement")), key=lambda name: ranking(scores[name]))
    write(output / "selection.json", {
        "selected": selected, "development": scores,
        "policy_sha256": digest(output / f"{selected}.npz"),
        "servo_sha256": digest(output / f"{selected}_servo.json"),
    })


if __name__ == "__main__":
    main()
