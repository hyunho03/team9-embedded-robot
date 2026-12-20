"""Measure approach, carry and placement at physics rate without changing motion."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gzip
from inspect import signature
import json
from pathlib import Path

import numpy as np

from .ee_policy import JAW
from .env import AdvancedEnv
from .evaluate import Episode, plain
from .policy import load_actor
from .release import sha256


DEVELOPMENT_SEEDS = (*range(41000, 41020), *range(48000, 48010))
_WINDOW = 101
_AXIS = np.linspace(-1, 1, _WINDOW)
_TREND = np.linalg.pinv(np.column_stack((np.ones(_WINDOW), _AXIS, _AXIS**2)))[0]


@dataclass
class Sample:
    time: float
    segment: int
    close_command: bool
    cube_position: np.ndarray
    cube_rotation: np.ndarray
    hand_position: np.ndarray
    hand_rotation: np.ndarray
    width: float
    bilateral_contact: bool
    robot_contact: bool
    floor_contact: bool
    stable_inside: bool


def _detrend(values):
    half = _WINDOW // 2
    trend = np.column_stack([np.convolve(column, _TREND, mode="valid") for column in values.T])
    return values[half:-half] - trend


def _rms(values):
    return float(np.sqrt(np.mean(np.sum(values**2, axis=1))))


def _yaw(rotation):
    return np.arctan2(rotation[1, 0], rotation[0, 0])


def _tilt(rotation):
    axis_alignment = np.clip(max(abs(rotation[2])), 0.0, 1.0)
    return float(np.degrees(np.arccos(axis_alignment)))


def _metrics(episode, samples, policy_fractions):
    events = dict(episode.info["event_times"])
    initial, final = samples[0], samples[-1]
    before_close = []
    for sample in samples:
        if sample.close_command:
            break
        before_close.append(sample)
    preclose_xy = [np.linalg.norm(sample.cube_position[:2] - initial.cube_position[:2])
                   for sample in before_close]
    yaw = np.array([_yaw(sample.cube_rotation) - _yaw(initial.cube_rotation) for sample in before_close])
    yaw = np.rad2deg(np.abs(np.arctan2(np.sin(yaw), np.cos(yaw))))
    carry = [sample for sample in samples if sample.segment == 4]
    if not any(sample.segment >= 0 for sample in samples) and "lift" in events:
        carry = [sample for sample in samples
                 if events["lift"] <= sample.time < events.get("setdown", final.time)]
    touchdown = next((sample for sample in samples if sample.time >= events.get("setdown", np.inf)), None)
    stable = next((sample for sample in samples
                   if sample.time >= events.get("setdown", np.inf) and sample.stable_inside), None)
    last_clamped = next((sample for sample in reversed(samples)
                         if sample.time >= events.get("setdown", np.inf) and sample.bilateral_contact), None)
    hold = float(episode.info.get("hold_time", 0.0))
    release = events.get("release")
    x, y, initial_yaw = episode.initial_pose
    servo_mode = getattr(episode.env, "servo_mode", "hold")
    result = {
        "seed": episode.seed, "initial_x_m": x, "initial_y_m": y, "initial_yaw_rad": initial_yaw,
        "servo_mode": servo_mode,
        "servo_fraction": None if servo_mode == "policy" else getattr(episode.env, "servo_fraction", 0.0),
        "applied_servo_fractions": sorted(set(policy_fractions)) if policy_fractions else None,
        "preclose_samples": len(before_close),
        "preclose_end_s": before_close[-1].time,
        "preclose_xy_max_mm": 1e3 * float(max(preclose_xy)),
        "preclose_yaw_max_deg": float(yaw.max()),
        "preclose_robot_contact": any(sample.robot_contact for sample in before_close),
        "carry_samples": len(carry),
        "carry_ee_rms_mm": None, "carry_ee_max_mm": None, "carry_wrist_rms_deg": None,
        "carry_relative_drift_mm": None, "carry_relative_rms_mm": None,
        "carry_opening_ptp_mm": None, "carry_bilateral_pct": None, "carry_floor_pct": None,
        "setdown_s": events.get("setdown"), "stable_setdown_s": stable.time if stable else None,
        "touchdown_tilt_deg": _tilt(touchdown.cube_rotation) if touchdown else None,
        "last_clamped_tilt_deg": _tilt(last_clamped.cube_rotation) if last_clamped else None,
        "release_s": release, "hold_start_s": final.time - hold if hold > 0 else None,
        "touchdown_to_release_s": release - touchdown.time if release is not None and touchdown else None,
        "touchdown_to_hold_start_s": final.time - hold - touchdown.time if hold > 0 and touchdown else None,
        "final_xy_error_mm": 1e3 * float(np.linalg.norm(final.cube_position[:2] - episode.env.goal_xy)),
        "hold_s": hold, "success": bool(episode.info["success"]), "elapsed_s": episode.time,
        "reason": episode.info["reason"], "total_reward": episode.total_reward, "events_s": events,
    }
    if carry:
        relative = np.asarray([sample.hand_rotation.T @ (sample.cube_position - sample.hand_position)
                               for sample in carry])
        result.update({
            "carry_relative_drift_mm": 1e3 * float(np.linalg.norm(relative - relative[0], axis=1).max()),
            "carry_opening_ptp_mm": 1e3 * float(np.ptp([sample.width for sample in carry])),
            "carry_bilateral_pct": 100 * sum(sample.bilateral_contact for sample in carry) / len(carry),
            "carry_floor_pct": 100 * sum(sample.floor_contact for sample in carry) / len(carry),
        })
        if len(carry) >= _WINDOW:
            hand = _detrend(np.asarray([sample.hand_position for sample in carry]))
            wrist = _detrend(np.asarray([sample.hand_rotation.reshape(-1) for sample in carry]))
            result.update({
                "carry_ee_rms_mm": 1e3 * _rms(hand),
                "carry_ee_max_mm": 1e3 * float(np.linalg.norm(hand, axis=1).max()),
                "carry_wrist_rms_deg": float(np.degrees(_rms(wrist) / np.sqrt(2))),
                "carry_relative_rms_mm": 1e3 * _rms(_detrend(relative)),
            })
    return result


def run_episode(env, actor, seed, *, pose=None, verify_trace=None):
    """Return one row at 500 Hz. If given, compare the entire saved control trace."""
    original_reset = env.reset
    if pose is not None:
        env.reset = lambda *, seed: original_reset(seed=seed, options={"cube_pose": pose})
    try:
        episode = Episode(env, actor, seed)
    finally:
        if pose is not None:
            del env.reset
    samples, policy_fractions = [], []
    original_update = env._tracker.update

    def record(sample, info, *, reset=False):
        control = {} if reset else getattr(actor, "last_control_info", {})
        ee_action = control.get("ee_policy_output")
        if reset:
            close = False
        elif ee_action is not None:
            close = ee_action[JAW] < env._released_angle
        else:
            close = env.control_targets[5] < env._released_angle
        samples.append(Sample(
            float(sample["sim_time"]), int(control.get("ee_policy_segment", -1)), close,
            sample["cube_pos"], sample["cube_rot"], sample["hand_pos"], sample["hand_rot"],
            float(sample["gripper_width_m"]), bool(sample["bilateral_contact"]),
            bool(sample["robot_cube_contact"]), bool(sample["floor_contact"]),
            bool(info["stable_on_surface"] and info["footprint_inside"]),
        ))

    def instrument(sample, dt):
        info = original_update(sample, dt)
        record(sample, info)
        return info

    record(env.last_sample, episode.info, reset=True)
    env._tracker.update = instrument
    trace = None
    try:
        if verify_trace is not None:
            trace = gzip.open(verify_trace, "rt", encoding="utf-8")
            if plain(episode.state()) != json.loads(next(trace)):
                raise ValueError(f"Seed {seed}: reset differs from frozen trace")
        while not episode.done:
            state = episode.step()
            if "servo_fraction" in episode.info:
                policy_fractions.append(episode.info["servo_fraction"])
            if trace is not None and plain(state) != json.loads(next(trace)):
                raise ValueError(f"Seed {seed}: control step {episode.steps} differs")
        if trace is not None and trace.readline():
            raise ValueError(f"Seed {seed}: saved trace is longer than replay")
        return _metrics(episode, samples, policy_fractions)
    finally:
        del env._tracker.update
        if trace is not None:
            trace.close()


def paired_summary(rows, baseline=None):
    summary = {"episodes": len(rows), "successes": sum(row["success"] for row in rows)}
    for key in ("preclose_xy_max_mm", "preclose_yaw_max_deg", "carry_ee_rms_mm",
                "carry_relative_drift_mm", "touchdown_to_hold_start_s", "final_xy_error_mm", "elapsed_s"):
        values = [row[key] for row in rows if row[key] is not None]
        summary[key] = {"count": len(values), "median": float(np.median(values)) if values else None,
                        "max": max(values) if values else None}
    if baseline is not None:
        references = {row["seed"]: row for row in baseline}
        if len(references) != len(rows) or set(references) != {row["seed"] for row in rows}:
            raise ValueError("Baseline and candidate seed sets differ")
        pairing = []
        for row in rows:
            old = references[row["seed"]]
            for location in ("initial_x_m", "initial_y_m", "initial_yaw_rad"):
                if old[location] != row[location]:
                    raise ValueError(f"Seed {row['seed']}: initial pose differs")
            delta = {}
            for key in ("preclose_xy_max_mm", "preclose_yaw_max_deg", "carry_ee_rms_mm",
                        "carry_relative_drift_mm", "final_xy_error_mm", "elapsed_s"):
                delta[key] = row[key] - old[key] if row[key] is not None and old[key] is not None else None
            pairing.append({"seed": row["seed"], "old_success": old["success"],
                            "new_success": row["success"], "candidate_minus_baseline": delta})
        summary["paired_delta"] = pairing
    return summary


def _worker(arguments):
    policy_file, servo, fraction, seed = arguments
    if "servo_mode" not in signature(AdvancedEnv).parameters:
        if servo != "hold" or fraction not in (0, None):
            raise ValueError("This frozen environment only supports hold commands")
        env = AdvancedEnv()
    else:
        env = AdvancedEnv(servo_mode=servo, servo_fraction=fraction)
    try:
        return run_episode(env, load_actor(policy_file, env), seed)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEVELOPMENT_SEEDS)
    parser.add_argument("--servo", choices=("hold", "linear", "policy"), default="hold")
    parser.add_argument("--servo-fraction", type=float)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--baseline", type=Path, help="Compute paired differences against these completed rows.")
    args = parser.parse_args()
    if not args.seeds or min(args.seeds) <= 9 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct development seeds above 9")
    if args.output.exists():
        parser.error("Output already exists")
    work = [(args.policy, args.servo, args.servo_fraction, seed) for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        rows = list(executor.map(_worker, work))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))["rows"] if args.baseline else None
    policy_hash = sha256(args.policy)
    result = {"policy_sha256": policy_hash, "physics_step_s": 0.002, "trend_samples": _WINDOW,
              "summary": paired_summary(rows, baseline), "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
