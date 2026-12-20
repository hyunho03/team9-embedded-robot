"""Screen recorded or simulated targets against Jetson driver speed limits."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from robot_io import JOINTS
from motion_stage import MAX_DIAGNOSTIC_POLICY_S, STAGES, stage_stop_reason


ROOT = Path(__file__).resolve().parent
PERIOD = 0.05
SEND_STEPS = ((1, 0.0), (13, 0.024), (25, 0.048))
EPSILON = 1e-9


def calibrated_limits(config):
    rows = [config["joints"][name] for name in JOINTS]
    signs, offsets, low, high, steps = np.asarray(
        [[row[key] for key in ("sign", "offset_rad", "min_rad", "max_rad", "max_step_rad")]
         for row in rows], dtype=float,
    ).T
    if (not np.isfinite([signs, offsets, low, high, steps]).all()
            or not np.isin(signs, (-1, 1)).all() or np.any(low >= high)
            or np.any((steps <= 0) | (steps > 0.15))):
        raise ValueError("Expected valid sign, limits, offsets and max_step_rad for each joint")
    endpoint_a = signs * low + offsets
    endpoint_b = signs * high + offsets
    return np.minimum(endpoint_a, endpoint_b), np.maximum(endpoint_a, endpoint_b), steps


def targets_at_send_times(ticks, until, duration):
    times, targets = [], []
    for elapsed, previous, target, fraction, segment in ticks:
        if stage_stop_reason(until, segment):
            break
        for step, offset in SEND_STEPS:
            when = elapsed + offset
            if when >= duration:
                break
            mix = fraction * (1.0 - step / 25)
            times.append(when)
            targets.append(target + mix * (previous - target))
    result = np.asarray(targets, dtype=float)
    if not times or result.shape != (len(times), len(JOINTS)) or not np.isfinite(result).all():
        raise ValueError("Expected a nonempty, finite six-joint target trace")
    return np.asarray(times, dtype=float), result


def from_reference(path):
    with np.load(path, allow_pickle=False) as archive:
        times = np.arange(len(archive["observations"])) * PERIOD
        if not np.allclose(archive["observations"][:, 0], times, rtol=0, atol=2e-6):
            raise ValueError("Reference does not follow the 50 ms cycle")
        initial = archive["previous_commands"][0].copy()
        ticks = list(zip(times, archive["previous_commands"], archive["commands"],
                         archive["servo_fractions"], archive["segments"], strict=True))
    return initial, ticks


def from_pose(pose, initial, duration, planned_end=False, diagnostic=False, until="full"):
    release = ROOT / "motion_001"
    sys.path.insert(0, str(release))
    from advanced_pick_place.control import joint_command
    from advanced_pick_place.env import AdvancedEnv
    from advanced_pick_place.evaluate import Episode
    from advanced_pick_place.policy import load_actor
    from advanced_pick_place.release import verify
    from advanced_pick_place import success

    manifest = verify(release)

    class CapturedPoseEnv(AdvancedEnv):
        def reset(self, *, seed=None, options=None):
            if initial is not None:
                self.initial_joint_positions = initial.copy()
            return super().reset(seed=seed, options={**(options or {}), "cube_pose": pose})

    env = CapturedPoseEnv()
    original_deadline = success.DEADLINE_SECONDS
    try:
        if diagnostic:
            # Only this local screening subprocess uses the longer field-test clock.
            # Contact, collision and invalid-state checks still run at every simulation step.
            success.DEADLINE_SECONDS = max(duration, original_deadline)
        if initial is not None and np.any(
            (initial < env.joint_ranges[:, 0]) | (initial > env.joint_ranges[:, 1])
        ):
            raise ValueError("Initial joints are outside the frozen model limits")
        actor = load_actor(release / manifest["policy_file"], env)
        episode = Episode(env, actor, 0)
        initial = env.control_targets
        ticks = []
        limit = duration
        while not episode.done and len(ticks) * PERIOD < limit:
            previous = env.control_targets
            state = episode.step()
            info = state["actor_task_space"]
            action = np.asarray(state["policy_output"])
            target, _ = joint_command(action, previous, env.joint_ranges, env.action_scale)
            fraction, segment = info["policy_servo_fraction"], info["ee_policy_segment"]
            ticks.append((len(ticks) * PERIOD, previous, target, fraction, segment))
            if planned_end:
                planned = float(actor.ends[-1])
                if diagnostic and planned > duration:
                    raise ValueError(f"Full diagnostic needs {planned:.3f} policy seconds; only {duration:g} requested")
                limit = min(duration, planned)
            # Keep the boundary tick as coverage evidence. The hardware command generator
            # excludes that tick, so there is no reason to simulate the rest of the task.
            if stage_stop_reason(until, segment):
                break
        # After simulator success in the last segment, the actor retains its last goal.
        # Continue the identical rate-limited commands for the requested hardware hold.
        if (until == "full" and ticks and episode.done and episode.info["success"]
                and segment == len(actor.trajectories[0]) - 1):
            while len(ticks) * PERIOD < limit:
                previous = target
                target, _ = joint_command(action, previous, env.joint_ranges, env.action_scale)
                ticks.append((len(ticks) * PERIOD, previous, target, fraction, segment))
        return initial, ticks, limit
    finally:
        success.DEADLINE_SECONDS = original_deadline
        env.close()


def first_issue(times, targets, initial, lower, upper, steps, hz, speeds):
    """Propagate reachable boxes for every possible fixed phase of the driver clock."""
    positions = times * hz
    # Cumulative driver update counts are constant between these phase edges.
    edges = np.unique(np.r_[0, 1, np.mod(-positions, 1)].round(12))
    phases = (edges[1:] + edges[:-1]) / 2
    count = np.zeros(len(phases), dtype=np.int64)
    reachable_low = np.broadcast_to(initial, (len(phases), len(JOINTS))).copy()
    reachable_high = reachable_low.copy()
    previous = initial
    per_update = speeds / hz
    for when, position, target in zip(times, positions, targets, strict=True):
        next_count = np.floor(position + phases).astype(np.int64)
        distance = (next_count - count)[:, None] * per_update
        available_low = np.maximum(reachable_low - distance, lower)
        available_high = np.minimum(reachable_high + distance, upper)
        for index, name in enumerate(JOINTS):
            details = dict(time_s=round(float(when), 6), joint=name,
                           target_rad=float(target[index]))

            if not lower[index] - EPSILON <= target[index] <= upper[index] + EPSILON:
                return dict(reason="target_outside_calibrated_limits", **details)
            if abs(target[index] - previous[index]) > steps[index] + EPSILON:
                return dict(reason="target_step_exceeds_limit",
                            max_step_rad=float(steps[index]), **details)
            surviving = available_low[:, index] <= available_high[:, index] + EPSILON
            band_low = target[index] - steps[index]
            band_high = target[index] + steps[index]
            reachable_low[:, index] = np.maximum(available_low[:, index], band_low)
            reachable_high[:, index] = np.minimum(available_high[:, index], band_high)
            viable = reachable_low[:, index] <= reachable_high[:, index] + EPSILON
            if not np.any(viable & surviving):
                closest = np.maximum(
                    available_low[surviving, index] - target[index],
                    target[index] - available_high[surviving, index],
                ).min()
                return dict(reason="tracking_band_unreachable", max_step_rad=float(steps[index]),
                            best_case_error_rad=float(closest), **details)
            # A phase eliminated by any joint must stay eliminated for all joints.
            viable &= surviving
            available_low[~viable] = np.inf
            available_high[~viable] = -np.inf
            reachable_low[~viable] = np.inf
            reachable_high[~viable] = -np.inf
        count, previous = next_count, target
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver-speeds", type=Path, required=True)
    parser.add_argument("--robot-config", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--reference", type=Path)
    source.add_argument("--pose", nargs=3, type=float, metavar=("X_M", "Y_M", "YAW_RAD"))
    parser.add_argument("--initial-joints", nargs=6, type=float, metavar="Q_RAD")
    parser.add_argument("--until", choices=STAGES, default="approach")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--half-speed", action="store_true", help="Double hardware intervals within the same wall-time budget")
    parser.add_argument("--diagnostic", action="store_true", help="Screen the complete half-speed field trial")
    parser.add_argument("--planned-end", action="store_true", help="Screen only until the learned motion ends")
    parser.add_argument("--json", action="store_true", help="Print machine-readable results (default)")
    args = parser.parse_args()
    try:
        if args.planned_end and args.pose is None:
            raise ValueError("--planned-end requires the live cube pose")
        config = json.loads(args.robot_config.read_text(encoding="utf-8"))
        speed_config = json.loads(args.driver_speeds.read_text(encoding="utf-8"))
        lower, upper, steps = calibrated_limits(config)
        hz = float(speed_config["control_hz"])
        speeds = np.asarray([speed_config["max_vel_rad_s"][name] for name in JOINTS], float)
        if not math.isfinite(hz) or hz <= 0 or not np.isfinite(speeds).all() or np.any(speeds <= 0):
            raise ValueError("Expected positive finite control_hz and max_vel_rad_s values")
        if args.diagnostic and not (args.half_speed and args.until == "full" and args.planned_end and args.pose is not None):
            raise ValueError("Diagnostic screening requires a live pose, --until full, --planned-end and --half-speed")
        max_wall_s = 2 * MAX_DIAGNOSTIC_POLICY_S if args.diagnostic else 30.0
        if not 0 < args.duration <= max_wall_s:
            raise ValueError(f"Expected duration in (0, {max_wall_s:g}] seconds")
        scale = 2 if args.half_speed else 1
        horizon = args.duration / scale
        if args.half_speed and not math.isclose(horizon / PERIOD, round(horizon / PERIOD), abs_tol=1e-7):
            raise ValueError("Half-speed duration must be a multiple of 0.1 seconds")
        override = None if args.initial_joints is None else np.asarray(args.initial_joints)
        if override is not None and not np.isfinite(override).all():
            raise ValueError("Expected six finite initial joint angles")
        if args.pose is None:
            reference = args.reference or ROOT / "reference" / "inference_samples.npz"
            initial, ticks = from_reference(reference)
            if override is not None:
                initial = override
        else:
            initial, ticks, horizon = from_pose(args.pose, override, horizon, args.planned_end,
                                                args.diagnostic, args.until)
        if not np.isfinite(initial).all() or np.any((initial < lower) | (initial > upper)):
            raise ValueError("Initial joints are outside the calibrated driver limits")
        times, targets = targets_at_send_times(ticks, args.until, horizon)
        times *= scale
        issue = first_issue(times, targets, initial, lower, upper, steps, hz, speeds)
        coverage_complete = (ticks[-1][0] + PERIOD >= horizon - EPSILON
                             or any(stage_stop_reason(args.until, tick[-1]) for tick in ticks))
        if issue is None and not coverage_complete:
            issue = dict(reason="trace_ended_before_requested_coverage")
        checked_targets = len(times)
        if issue is not None and "time_s" in issue:
            checked_targets = int(np.searchsorted(times, issue["time_s"] + EPSILON))
    except (IndexError, KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps({
        "feasible": issue is None,
        "hardware_time_scale": scale,
        "verified_scope": "necessary tracking conditions under the supplied driver speed caps and nominal clock",
        "trace_last_target_s": round(float(times[-1]), 6),
        "screened_policy_horizon_s": horizon,
        "scheduled_targets": len(times),
        "checked_targets": checked_targets,
        "coverage_complete": coverage_complete,
        "first_issue": issue,
    }, indent=2, allow_nan=False))
    return 0 if issue is None else 1


if __name__ == "__main__":
    sys.exit(main())
