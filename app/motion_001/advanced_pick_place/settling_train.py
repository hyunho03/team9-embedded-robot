"""Train and compare smooth direct EE placement using physical episode returns."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from .ee_policy import DISTAL, DURATION, JAW, RATE, load_ee_policy
from .env import AdvancedEnv
from .motion_metrics import run_episode


PROTOTYPE_SEEDS = tuple(range(52000, 52005))
TRAIN_SEEDS = tuple(range(52100, 52112))
DEV_SEEDS = (*range(41000, 41020), *range(48000, 48010))
RANDOM_SEED = 712034

# Fraction of packet with interpolation, then correction to the actor's
# lift rate, carry rate, seating rate, height, orientation, jaw, dwell,
# withdrawal height and rate, and seating XY correction.
POPULATION = (
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (1.0, 0.0, -0.012, -0.020, -0.0007, 0.012, -0.004, 0.20, -0.0005, -0.014, 0.0008, 0.0),
    (1.0, 0.0, -0.022, -0.025, 0.0005, -0.017, -0.006, 0.20, -0.0010, -0.020, 0.0007, 0.0005),
    (1.0, -0.010, 0.005, 0.012, -0.0004, 0.020, 0.002, 0.30, -0.0008, -0.028, 0.0014, -0.0003),
    (1.0, 0.0, -0.010, -0.005, 0.0006, 0.016, -0.006, 0.34, -0.0013, -0.009, 0.0011, 0.0002),
    (0.84, 0.0, -0.025, -0.015, -0.0004, -0.018, -0.006, 0.18, -0.0006, -0.020, 0.0009, 0.0),
    (0.68, 0.0, -0.012, 0.003, 0.0003, 0.012, -0.003, 0.22, -0.0004, -0.014, 0.0010, -0.0003),
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def refined_actor(actor, parameters):
    """Apply learned direct outputs only from lift onward."""
    (_, lift_rate, carry_rate, seating_rate, seating_z, seating_axis, grip, dwell,
     withdraw_z, withdraw_rate, seating_x, seating_y) = parameters
    offsets = actor.offsets.copy()
    offsets[3, RATE] += lift_rate
    offsets[4, RATE] += carry_rate
    offsets[5, RATE] += seating_rate
    offsets[5, :3] += [seating_x, seating_y, seating_z]
    offsets[5, DISTAL.stop - 1] += seating_axis
    offsets[5, JAW] += grip
    offsets[5, DURATION] += dwell
    offsets[6, 2] += withdraw_z
    offsets[6, RATE] += withdraw_rate
    return actor.with_offsets(offsets)


def packet_actor(parent, parameters, mode):
    actor = refined_actor(parent, parameters)
    if mode == "carry":
        profile = np.zeros(len(actor.pose_frames))
        profile[4] = parameters[0]
        actor = actor.with_servo_profile(profile)
    return actor


_paths = None
_actors = None
_envs = None


def initialize(paths):
    global _paths, _actors, _envs
    _paths, _actors, _envs = paths, {}, {}


def run(job):
    name, seed, parameters, mode = job
    if name not in _actors:
        _actors[name] = load_ee_policy(_paths[name])
    fraction = float(parameters[0])
    servo = ("policy", 0.0) if mode == "carry" else (mode, fraction)
    if servo not in _envs:
        _envs[servo] = AdvancedEnv(servo_mode=servo[0], servo_fraction=servo[1])
    env = _envs[servo]
    actor = packet_actor(_actors[name], parameters, mode).bind(env)
    result = run_episode(env, actor, seed)
    cube_xy = env.last_sample["cube_pos"][:2]
    result["final_center_error_mm"] = float(1000 * np.linalg.norm(cube_xy - [0.390, 0.0]))
    setdown, release = result.get("stable_setdown_s"), result.get("release_s")
    # Events come from the common judge. Carrying or dropping near the goal
    # cannot improve the placement terms until a valid release has occurred.
    result["stable_to_release_s"] = release - setdown if setdown is not None and release is not None else None
    return {"name": name, "seed": seed, "policy_profile": mode, "profile_peak_fraction": fraction, **result}


def number(row, keys):
    return next((float(row[key]) for key in keys if row.get(key) is not None), 0.0)


def compare(rows):
    successes = sum(row["success"] for row in rows)
    returns = np.asarray([number(row, ("total_reward", "reward", "simulator_return")) for row in rows])
    samples = [row for row in rows if row.get("carry_ee_rms_mm") is not None]
    shake = np.asarray([row["carry_ee_rms_mm"] for row in samples])
    placed = [row for row in rows if row["success"]]
    center = np.asarray([row["final_center_error_mm"] for row in placed])
    release = np.asarray([row["stable_to_release_s"] for row in placed if row["stable_to_release_s"] is not None])
    touchdown_to_hold = np.asarray([
        row["touchdown_to_hold_start_s"] for row in placed if row.get("touchdown_to_hold_start_s") is not None
    ])
    tilt = np.asarray([row["touchdown_tilt_deg"] for row in placed if row.get("touchdown_tilt_deg") is not None])

    def distribution(values):
        if len(values) == 0:
            return None
        return {"mean": float(values.mean()), "median": float(np.median(values)), "worst": float(values.max())}

    return {
        "successes": successes, "count": len(rows), "mean_return": float(returns.mean()),
        "median_carry_vibration_mm": float(np.median(shake)) if len(shake) else None,
        "max_carry_vibration_rms_mm": float(shake.max()) if len(shake) else None,
        "max_carry_vibration_peak_mm": max(
            (row["carry_ee_max_mm"] for row in samples if row.get("carry_ee_max_mm") is not None),
            default=None,
        ),
        "carry_measurement_count": len(samples),
        "successful_final_center_error_mm": distribution(center),
        "stable_setdown_to_release_s": distribution(release),
        "touchdown_to_continuous_hold_s": distribution(touchdown_to_hold),
        "touchdown_tilt_deg": distribution(tilt),
        "score": float(
            returns.mean() - 0.25 * (shake.mean() if len(shake) else 5.0)
            - 0.16 * (center.mean() if len(center) else 12.5)
            - 0.11 * (release.mean() if len(release) else 5.0)
        ),
    }


def ranking(detail):
    return detail["successes"], detail["score"]


def fit_population(pool, output, population, seeds, generation):
    records = []
    with (output / "optimization.jsonl").open("a", encoding="utf-8") as stream:
        for index, (mode, parameters) in enumerate(population):
            jobs = (("stage1", seed, parameters, mode) for seed in seeds)
            rows = list(pool.map(run, jobs))
            record = {
                "generation": generation, "proposal": index, "parameters": list(parameters), "profile": mode,
                **compare(rows), "trials": rows,
            }
            print(json.dumps(record), file=stream, flush=True)
            print(f"Generation {generation} proposal {index}: "
                  f"{record['successes']}/{record['count']} score={record['score']:.5f}", flush=True)
            records.append(record)
    return records


def freeze_sources(output, parent, baseline, mode, population, seeds):
    package = Path(__file__).resolve().parent
    source = output / "source_snapshot"
    source.mkdir()
    for name in (
        "settling_train.py", "ee_policy.py", "env.py", "control.py",
        "success.py", "motion_metrics.py", "observation.py", "reward.py",
    ):
        shutil.copy2(package / name, source / name)
    shutil.copytree(package / "models", source / "models")
    if (package / "contracts").is_dir():
        shutil.copytree(package / "contracts", source / "contracts")
    shutil.copy2(parent, output / "stage1_input.npz")
    shutil.copy2(baseline, output / "baseline_input.npz")
    write(output / "configuration.json", {
        "mode": mode, "training_started_utc": datetime.now(timezone.utc).isoformat(),
        "training_seeds": seeds, "development_seeds": [] if mode == "prototype" else DEV_SEEDS,
        "random_seed": RANDOM_SEED, "initial_population": population,
        "stage1_sha256": digest(output / "stage1_input.npz"),
        "baseline_sha256": digest(output / "baseline_input.npz"),
        "source_sha256": {
            path.relative_to(source).as_posix(): digest(path)
            for path in sorted(source.rglob("*")) if path.is_file()
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", default=3, choices=(2, 3), type=int)
    parser.add_argument("--prototype", action="store_true")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    seeds = PROTOTYPE_SEEDS if args.prototype else TRAIN_SEEDS
    zero = tuple(0.0 for _ in POPULATION[0])
    population = [
        ("hold", zero),
        ("linear", POPULATION[5]),
        ("carry", POPULATION[0]),
        ("carry", POPULATION[1]),
        ("carry", POPULATION[2]),
        ("carry", POPULATION[3]),
        ("carry", POPULATION[4]),
        ("carry", POPULATION[6]),
    ]
    if args.prototype:
        population = [("hold", zero), ("carry", POPULATION[0]), ("carry", POPULATION[1]),
                      ("linear", POPULATION[5])]
    freeze_sources(output, args.parent, args.baseline, "prototype" if args.prototype else "fit", population, seeds)
    paths = {"baseline": output / "baseline_input.npz", "stage1": output / "stage1_input.npz"}
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize, initargs=(paths,)) as pool:
        records = fit_population(pool, output, population, seeds, 0)
        leaders = sorted(
            (record for record in records[1:] if any(record["parameters"][1:])),
            key=ranking, reverse=True,
        )
        if not args.prototype:
            center = np.asarray(leaders[0]["parameters"])
            spread = np.array([
                0.0, 0.0, 0.006, 0.008, 0.00024, 0.009, 0.003, 0.08,
                0.0003, 0.010, 0.0004, 0.0003,
            ])
            rng = np.random.default_rng(RANDOM_SEED)
            perturbation = rng.normal(size=(2, len(spread))) * spread
            refined = np.r_[center + perturbation, center - perturbation]
            followup = fit_population(pool, output, [(leaders[0]["profile"], row) for row in refined], seeds, 1)
            leaders = sorted([*leaders, *followup], key=ranking, reverse=True)
        parents = [("baseline", ("hold", zero)), ("stage1", ("hold", zero))]
        kinds = dict(parents)
        actor = load_ee_policy(paths["stage1"])
        for index, leader in enumerate(leaders[:2], start=1):
            name = f"stage2_{index:02d}"
            parameters = leader["parameters"]
            mode = leader["profile"]
            kinds[name] = (mode, parameters)
            packet_actor(actor, parameters, mode).save(output / f"{name}.npz")
            servo = {"mode": "policy"} if mode == "carry" else {"mode": mode, "linear_fraction": parameters[0]}
            write(output / f"{name}_servo.json", servo)
        if args.prototype:
            return
        results = {}
        with (output / "development.jsonl").open("x", encoding="utf-8") as stream:
            for name, (mode, parameters) in kinds.items():
                parent = name if name in paths else "stage1"
                jobs = ((parent, seed, parameters, mode) for seed in DEV_SEEDS)
                rows = []
                for row in pool.map(run, jobs):
                    row["name"] = name
                    rows.append(row)
                    print(json.dumps(row), file=stream, flush=True)
                results[name] = {
                    **compare(rows), "common20": compare(rows[:20]), "secondary10": compare(rows[20:]),
                }
                print(name, results[name], flush=True)
    trained = (name for name in results if name.startswith("stage2"))
    selected = max(trained, key=lambda name: ranking(results[name]))
    write(output / "selection.json", {
        "selected": selected, "development": results,
        "policy_sha256": digest(output / f"{selected}.npz"),
        "servo_sha256": digest(output / f"{selected}_servo.json"),
        "meets_stage1_success_count": results[selected]["successes"] >= results["stage1"]["successes"],
    })


if __name__ == "__main__":
    main()
