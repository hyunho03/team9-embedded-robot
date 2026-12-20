"""Plan a measured-start, open-jaw motion to a standoff over the detected cube.

Runs in the policy environment only. No ROS imports or actuator access.
"""
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np

from check_driver import calibrated_limits, first_issue
from elbow_correction import ELBOW, MAX_TRIM, TICK
from fix6_motion import transition
from policy_runner import PolicyRunner
from robot_io import JOINTS, _numbers


APP = Path(__file__).resolve().parent
PERIOD = .05
FRACTION = .5
EXTRA_HEIGHT_M = .025
MIN_BOARD_M = .005
MIN_CUBE_M = .012
RISE_LIMIT = .023
# Effective stiffness/damping hypotheses from the two archived runs. These
# parameters are only used by physics preflight, never sent to the driver.
START_MODELS = ((9.575590956, .536843487), (10.556073271, 1.023570159))


def trajectory(start, goal, caps, *, ramp=.5):
    """One synchronized joint segment with equal speed ramps at each end."""
    delta = goal - start
    period_count = math.ceil((max(ramp, float(np.max(abs(delta) / caps))) + ramp) / PERIOD)
    duration = period_count * PERIOD
    if duration > 22:
        raise ValueError("Path too long for this trial")
    t = np.arange(1, period_count + 1) * PERIOD
    u = np.where(t < ramp, t*t / (2*ramp), t - ramp / 2)
    u = np.where(t > duration - ramp, duration-ramp - (duration-t)**2 / (2*ramp), u)
    commands = start + np.outer(u / (duration - ramp), delta)
    commands[-1] = goal
    if np.any(abs(np.diff(np.vstack([start, commands]), axis=0)) > PERIOD * caps + 1e-10):
        raise ValueError("Speed cap exceeded")
    return t, commands


def hover_trajectory(start, goal, caps):
    """Give the decreasing elbow a short head start, then rejoin the same ramp."""
    times, commands = trajectory(start, goal, caps)
    if start[ELBOW]-goal[ELBOW] < .06:
        raise ValueError("Unverified elbow direction or insufficient approach travel")
    lead = np.minimum(.16*times, .040 + .06*np.maximum(0., times-.25))
    lead = np.minimum(lead, .06)
    commands[:, ELBOW] = np.minimum(commands[:, ELBOW], start[ELBOW]-lead)
    steps = np.diff(np.vstack([start, commands]), axis=0)
    if np.any(abs(steps) > PERIOD*caps+1e-10) or np.any(steps[:, ELBOW] > 1e-10):
        raise ValueError("Invalid elbow lead-in")
    return times, commands


def startup_screen(env, pose, start, commands, low, high, steps):
    """Reject sag even without support, allowing one period before target delivery."""
    m, d = env.model, env.data
    motor = env.actuator_ids[ELBOW]
    gain, bias = m.actuator_gainprm[motor].copy(), m.actuator_biasprm[motor].copy()
    trials = {}
    try:
        for kp, kv in START_MODELS:
            env.reset(seed=0, options={"cube_pose": pose})
            m.actuator_gainprm[motor, 0] = kp
            m.actuator_biasprm[motor, 1:3] = [-kp, -kv]
            states = [start]
            for cmd in [start, *commands[:round(1.5/PERIOD)]]:
                if np.any(abs(cmd-env.joint_positions) > steps):
                    raise ValueError("Startup tracking guard exceeded")
                d.ctrl[env.actuator_ids] = np.rint(cmd/TICK)*TICK
                for _ in range(env.frame_skip):
                    mujoco.mj_step(m, d)
                    states.append(env.joint_positions.copy())
            trials[f"startup_{kp:.4f}"] = np.asarray(states)
    finally:
        m.actuator_gainprm[motor] = gain
        m.actuator_biasprm[motor] = bias
    peak = max(np.max(q[:, ELBOW])-start[ELBOW] for q in trials.values())
    if peak > RISE_LIMIT:
        raise ValueError(f"Startup elbow rise {peak:.6f} exceeds {RISE_LIMIT} rad")
    floor, cube, _ = clearance(env, trials, low, high)
    return floor, cube, float(peak)


def approach_goal(policy, pose, start, *, reverse=False):
    # Request only the learned first task-space target. Do not replay the
    # actor's timed descent or substitute its first, possibly saturated IK.
    prediction = policy.tick(dict(elapsed_s=0., initial_cube_pose=pose.tolist(), joints_rad=start.tolist()))
    if prediction["segment"] != 0:
        raise ValueError("Expected approach as first policy segment")
    desired = np.array(policy.actor.targets[0, :9], dtype=float, copy=True)
    if reverse:
        desired[3:6] *= -1
    desired[2] += EXTRA_HEIGHT_M
    jaw = float(prediction["goal_joints_rad"][5])
    if not .40 <= jaw <= .46 or start[5] > jaw:
        raise ValueError("Policy must open the jaws for approach")
    ik = policy.actor.kinematics
    lo, hi = policy.env.joint_ranges[:5].T
    candidates = []
    # Seeds are numerical guesses only. None is an intermediate command.
    for seed in (start[:5], np.array([0., -.55, .85, .6, -1.5]),
                 np.array([0., -.55, .85, .6, 1.5])):
        angles = ik.solve(desired, seed)
        if not np.isfinite(angles).all() or np.any((angles < lo+.03) | (angles > hi-.03)):
            continue
        xyz, normal, distal = ik.forward(angles)
        error = float(np.linalg.norm(xyz - desired[:3]))
        if (error > .003 or np.linalg.norm(xyz[:2] - pose[:2]) > .005
                or np.linalg.norm(normal-desired[3:6]) > .10
                or np.linalg.norm(distal-desired[6:9]) > .10):
            continue
        candidates.append((float(np.linalg.norm(angles-start[:5])), np.r_[angles, jaw], error))
    if not candidates:
        raise ValueError("No accurate approach IK away from joint limits")
    _, goal, error = min(candidates, key=lambda x: x[0])
    return goal, error, desired[:3]


def pickup_targets(targets, pose, reverse, *, open_reach, half_size):
    """Keep the same cube faces and mirror the open descent around the cube."""
    pickup = np.array(targets[:4, :10], dtype=float, copy=True)
    if pickup.shape != (4, 10) or not np.isfinite(pickup).all():
        raise ValueError("Invalid pickup landmarks")
    if reverse:
        pickup[:, 3:6] *= -1
        # Only one finger moves. Reflect the policy's descent offset along
        # the nearest cube-face normal, preserving the tangential component.
        c, s = math.cos(pose[2]), math.sin(pose[2])
        axes = np.array([[c, s], [-s, c]])
        axis = axes[np.argmax(abs(axes @ pickup[1, 3:5]))]
        pickup[1, :2] -= 2 * ((pickup[1, :2] - pose[:2]) @ axis) * axis
        # The mobile pad can now point down. Raise the requested center by
        # the pad's vertical projection, using the open span, then the cube
        # face distance as the fingers close. Keep the lift goal unchanged.
        pickup[1, 2] += open_reach * max(0., -pickup[1, 5])
        pickup[2, 2] += half_size * max(0., -pickup[2, 5])
    return pickup


def clearance(env, traces, lower, upper):
    """Screen interpolated configurations with the measured cube in the scene."""
    m, d = env.model, env.data
    jaws = sorted(env._fixed_geoms | env._moving_geoms)
    centers, radii = [], []
    for geom in jaws:
        mesh = m.geom_dataid[geom]
        if mesh < 0:
            raise ValueError("Expected jaw meshes")
        first = m.mesh_vertadr[mesh]
        mesh_points = m.mesh_vert[first:first+m.mesh_vertnum[mesh]].astype(float)
        lo, hi = mesh_points.min(axis=0), mesh_points.max(axis=0)
        centers.append((lo+hi)/2)
        radii.append((hi-lo)/2)
    centers, radii = np.array(centers), np.array(radii)
    floor = d.geom_xpos[env._floor_geom_id, 2] + m.geom_size[env._floor_geom_id, 2]
    # Enclose the cube at every possible yaw; distance to the containing
    # boxes is a lower bound on the actual mesh-to-cube distance.
    cube = d.geom_xpos[env._cube_geom_id].copy()
    extent = env.cube_half_size * np.array([math.sqrt(2), math.sqrt(2), 1.])
    minimum_floor, minimum_cube = math.inf, math.inf
    ends = {}
    for label, trace in traces.items():
        if (not np.isfinite(trace).all() or np.any(trace < lower) or np.any(trace > upper)):
            raise ValueError(f"{label}: path outside robot or simulation joint limits")
        for q in trace:
            d.qpos[env.joint_qpos_addresses] = q
            mujoco.mj_forward(m, d)
            measured = env.measure()
            if measured["unsafe_collision"] or measured["robot_cube_contact"]:
                raise ValueError(f"{label}: simulated collision or premature cube contact")
            rotation = d.geom_xmat[jaws].reshape(-1,3,3)
            center = d.geom_xpos[jaws] + np.einsum("ijk,ik->ij", rotation, centers)
            radius = np.einsum("ijk,ik->ij", abs(rotation), radii)
            bottom = float((center[:,2]-radius[:,2]).min())
            gap = float(np.linalg.norm(np.maximum(0., abs(center-cube)-radius-extent), axis=1).min())
            minimum_floor = min(minimum_floor, bottom - floor)
            minimum_cube = min(minimum_cube, gap)
            if not math.isfinite(bottom+gap) or bottom-floor < MIN_BOARD_M or gap < MIN_CUBE_M:
                raise ValueError(f"{label}: jaw gaps board={bottom-floor:.5f} cube={gap:.5f} m")
        ends[label] = (measured["hand_pos"]*1000).round(3).tolist()
    return minimum_floor, minimum_cube, ends


def replay(env, pose, commands, steps):
    """Replay the 20 Hz command sequence through MuJoCo's 2 ms actuators."""
    env.reset(seed=0, options={"cube_pose": pose})
    settled = 0
    peak = np.zeros(6)
    for index, command in enumerate([*commands, *([commands[-1]] * 10)]):
        peak = np.maximum(peak, abs(command - env.joint_positions))
        if not np.isfinite(peak).all() or np.any(peak > steps):
            raise ValueError("Simulated following error exceeds the driver guard")
        env.data.ctrl[env.actuator_ids] = command
        for _ in range(env.frame_skip):
            mujoco.mj_step(env.model, env.data)
            if env.data.ncon:
                contact = env._measure_contacts(env.data.xpos[env._cube_body_id],
                                                env.data.xmat[env._cube_body_id].reshape(3,3))
                if contact[4] or contact[5]:
                    raise ValueError("Contact during direct approach dynamics check")
        if index >= len(commands):
            settled = settled+1 if np.all(abs(command-env.joint_positions) <= .025) else 0
    if settled < 3:
        raise ValueError("Simulated approach did not settle")
    return peak.round(6).tolist()


def preview_pickup(policy, pose, hover, reverse, low, high, steps, limits):
    """Continue from replay's settled state. Never export pickup commands to ROS."""
    from advanced_pick_place.success import GRASP_DWELL, TaskTracker

    env, ik = policy.env, policy.actor.kinematics
    m, d = env.model, env.data
    tracker = TaskTracker(surface_z=env.surface_z, cube_half_size=env.cube_half_size)
    previous = hover
    wrist = []
    contacts = {}
    max_drift = 0.
    mujoco.mj_step1(m, d)
    settled = env.measure()
    tracker.update(dict(settled, sim_time=d.time), 0.)
    reach = (d.site_xpos[env.moving_pad_site_id] - d.site_xpos[env.grasp_site_id])
    open_reach = float(reach @ d.site_xmat[env.grasp_site_id].reshape(3, 3)[:, 0])
    targets = pickup_targets(policy.actor.targets, pose, reverse, open_reach=open_reach,
                             half_size=env.cube_half_size)
    jaws = env._fixed_geoms | env._moving_geoms
    descent_contact = False
    for stage, target in zip(("lower", "descend", "close", "lift"), targets, strict=True):
        angles = ik.solve(target[:9], previous[:5])
        xyz, normal, distal = ik.forward(angles)
        if (not np.isfinite(angles).all() or np.linalg.norm(xyz-target[:3]) > .003
                or np.linalg.norm(normal-target[3:6]) > .10
                or np.linalg.norm(distal-target[6:9]) > .10
                or abs(angles[4]-hover[4]) >= math.pi/2):
            raise ValueError(f"{stage}: inaccurate IK or wrist branch change")
        # Keep both descent segments fully open, including the transition
        # from the raised Direct hover to the first learned landmark.
        opened = stage in ("lower", "descend")
        goal = np.r_[angles, hover[5] if opened else target[9]]
        times, commands = trajectory(previous, goal, FRACTION * limits)
        if stage == "close":
            # Allow a late second pad contact to meet the existing dwell rule.
            hold = math.ceil(GRASP_DWELL / PERIOD)
            times = np.r_[times, times[-1] + PERIOD * np.arange(1, hold+1)]
            commands = np.vstack([commands, np.tile(goal, (hold, 1))])
        issue = first_issue(times, commands, previous, low, high, steps, 30, limits)
        if issue:
            raise ValueError(f"{stage}: driver check failed: {issue}")
        wrist.append(round(math.degrees(goal[4]), 4))
        stage_start = d.time
        for command in commands:
            if np.any(abs(command-env.joint_positions) > steps):
                raise ValueError(f"{stage}: simulated following error")
            d.ctrl[env.actuator_ids] = command
            for _ in range(env.frame_skip):
                prior = d.time
                mujoco.mj_step2(m, d)
                mujoco.mj_step1(m, d)
                if d.time <= prior or not env._finite_physics():
                    raise ValueError(f"{stage}: invalid dynamics")
                sample = env.measure()
                sample["sim_time"] = d.time
                info = tracker.update(sample, env.physics_dt)
                if info["terminated"] or "drop" in info["events"]:
                    raise ValueError(f"{stage}: {info['reason'] or 'drop'}")
                for contact in d.contact:
                    if contact.dist <= 0 and env._floor_geom_id in contact.geom and (
                            contact.geom1 in jaws or contact.geom2 in jaws):
                        raise ValueError(f"{stage}: jaw touches board")
                if opened:
                    descent_contact |= bool(sample["robot_cube_contact"])
                    if descent_contact:
                        raise ValueError(f"{stage}: premature cube contact")
                if stage == "close":
                    for side in ("fixed", "moving"):
                        if sample[side+"_contact"] and side not in contacts:
                            contacts[side] = round(d.time-stage_start, 4)
                max_drift = max(max_drift, float(np.linalg.norm(sample["cube_pos"][:2]-pose[:2])))
        if stage == "close":
            opposed_at_close = bool(sample["opposed_contact"])
            if not (opposed_at_close and info["grasp_valid"]):
                raise ValueError("close: no stable opposing grasp")
        previous = goal
    if not info["lift_valid"] or not sample["opposed_contact"]:
        raise ValueError("lift: cube not held clear of the board")
    lift = sample["cube_pos"][2] - env.surface_z - env.cube_half_size
    return dict(descent_contact=descent_contact, opposed_at_close=opposed_at_close,
                lift_mm=round(float(lift)*1000, 3),
                max_cube_xy_drift_mm=round(max_drift*1000, 3), first_contact_s=contacts,
                height_adjust_mm=((targets[1:3, 2]-policy.actor.targets[1:3, 2])*1000).round(4).tolist(),
                descent_offset_mm=((targets[1, :2]-pose[:2])*1000).round(4).tolist(),
                wrist_deg=wrist, end_s=round(d.time, 3)), tracker


def plan(request, policy, config_dir=APP.parent/"config", *, after_lift=None):
    """Plan open hover. Only an in-process simulation can request a continuation."""
    start = np.array(_numbers(request["start_rad"], 6, "Measured joints"))
    correct = request.get("elbow_correction", False)
    fix6 = request.get("fix6", False)
    if type(fix6) is not bool or (fix6 and correct is not True):
        raise ValueError("fix6 requires checked elbow correction")
    if type(correct) is not bool:
        raise ValueError("Expected a boolean elbow_correction")
    if not np.any(start):
        raise ValueError("All six measured joints are zero; verify folded arm feedback")
    pose = np.array(_numbers(request["pose"], 3, "Camera pose"))
    robot = json.loads((config_dir/"robot.v1.json").read_bytes())
    speeds = json.loads((config_dir/"driver-speeds.json").read_bytes())
    profile = json.loads((APP/"direct_profile.json").read_bytes())
    if profile["schema"] != "direct_start_v1":
        raise ValueError("Invalid field residual profile schema")
    _numbers(profile["start_rad"], len(JOINTS), "Recorded residual profile start")
    limits = np.array(_numbers([speeds["max_vel_rad_s"][j] for j in JOINTS], 6, "Driver speeds"))
    if not np.allclose(limits, [.35,.35,.35,.45,.55,.60], rtol=0, atol=1e-10) or speeds["control_hz"] != 30:
        raise ValueError("Direct approach is validated for the baseline driver only")
    low, high, steps = calibrated_limits(robot)
    env = policy.env
    low = np.maximum(low, env.joint_ranges[:, 0])
    high = np.minimum(high, env.joint_ranges[:, 1])
    for name, angle, lower, upper in zip(JOINTS, start, low, high, strict=True):
        if not lower <= angle <= upper:
            raise ValueError(
                f"Measured start outside limits: {name} {angle:.8f} rad, "
                f"allowed [{lower:.8f}, {upper:.8f}] rad"
            )
    # Replay the measured signed residual curve as a second stress scenario.
    # It is not a motor offset and is never added to the actual commands.
    residual = np.asarray(profile["residual_rad"], dtype=float)
    if residual.shape != (21, 6) or not np.isfinite(residual).all() or np.any(abs(residual) >= steps):
        raise ValueError("Invalid field residuals")
    env.initial_joint_positions = start.copy()
    env.reset(seed=0, options={"cube_pose": pose})
    candidates, rejected = [], {}
    for orientation in ("original", "reversed"):
        reverse = orientation == "reversed"
        try:
            goal, error, requested = approach_goal(policy, pose, start, reverse=reverse)
            candidates.append((orientation, goal, error, requested))
        except ValueError as exc:
            rejected[orientation] = str(exc)

    # Compare real joint travel, without wrapping through the wrist stops.
    candidates.sort(key=lambda item: abs(item[1][4]-start[4]))
    for orientation, goal, error, requested in candidates:
        try:
            env.reset(seed=0, options={"cube_pose": pose})
            result = checked_hover(env, start, pose, goal, error, requested, low, high,
                                   steps, limits, residual, profile["source"], correct, fix6)
            preview, tracker = preview_pickup(policy, pose, goal, orientation == "reversed",
                                              low, high, steps, limits)
        except ValueError as exc:
            rejected[orientation] = str(exc)
            continue
        result["summary"].update(
            orientation=orientation, pickup_preview=preview, rejected_orientations=rejected,
            wrist_travel_deg={key: round(math.degrees(q[4]-start[4]), 4)
                              for key, q, *_ in candidates},
        )
        # A failed transfer must not change the already validated wrist branch.
        # Keep the cube, physics clock, command and task history continuous.
        if after_lift is not None:
            result["summary"]["transfer_preview"] = after_lift(
                policy, pose, env.control_targets, orientation == "reversed",
                low, high, steps, limits, tracker,
            )
        return result
    raise ValueError(f"No valid hover and pickup path: {rejected}")


def checked_hover(env, start, pose, goal, error, requested, low, high, steps, limits, residual, source,
                  correct=False, fix6=False):
    times, commands = hover_trajectory(start, goal, FRACTION * limits)
    if fix6:
        commands = np.asarray(transition(start, commands))
        times = np.arange(1, len(commands)+1)*PERIOD
    issue = first_issue(times, commands, start, low, high, steps, 30, limits)
    if issue:
        raise ValueError(f"Driver tracking check failed: {issue}")
    # Subdivide the actual, no longer linear, joint path at <= .004 rad.
    path = np.vstack([start, commands])
    slices = max(1, math.ceil(float(np.max(abs(np.diff(path, axis=0)))) / .004))
    samples = np.linspace(0., len(commands), len(commands)*slices+1)
    nominal = np.column_stack([np.interp(samples, np.arange(len(path)), col) for col in path.T])
    axis = np.argmax(abs(goal-start))
    u = (nominal[:, axis]-start[axis])/(goal[axis]-start[axis])
    delta = np.column_stack([np.interp(u, np.linspace(0., 1., 21), column) for column in residual.T])
    stressed = nominal + delta
    traces = {"nominal": nominal, "field_replay": stressed}
    if correct:
        # Screen the entire trim interval as well as its encoder rounding.
        for key, base in (("trim", goal), ("trim_field", stressed[-1])):
            sweep = np.tile(base, (41, 1))
            sweep[:, ELBOW] -= np.linspace(0., MAX_TRIM, len(sweep))
            traces[key] = sweep
            traces[key+"_ticks"] = np.rint(sweep/TICK)*TICK
    floor, cube, ends = clearance(env, traces, low, high)
    start_floor, start_cube, rise = startup_screen(env, pose, start, commands, low, high, steps)
    floor, cube = min(floor, start_floor), min(cube, start_cube)
    peak = replay(env, pose, commands, steps)
    summary = dict(
        fix4_checked=True, trim_checked_rad=MAX_TRIM if correct else 0.,
        start_elbow_rise_limit_rad=RISE_LIMIT, peak_start_rise_rad=rise,
        startup_board_mm=round(start_floor*1000, 3), startup_cube_mm=round(start_cube*1000, 3),
        stage="open_hover", policy="motion_001", speed_fraction=FRACTION,
        nominal_s=round(float(times[-1]), 3), waypoints_rad=[goal.tolist()],
        min_jaw_floor_mm=round(1000*floor, 3), min_cube_clearance_mm=round(1000*cube, 3),
        predicted_grasp_mm=ends["nominal"], field_replay_grasp_mm=ends["field_replay"],
        requested_grasp_mm=(1000*requested).round(3).tolist(), ik_error_mm=round(1000*error, 3),
        samples_per_trace=len(u), residual_source=source, simulation_peak_error_rad=peak,
    )
    if fix6:
        summary["fix6"] = True
    return dict(commands_rad=commands.tolist(), period_s=PERIOD, goal_rad=goal.tolist(), summary=summary)


if __name__ == "__main__":
    runner = PolicyRunner(APP / "motion_001")
    try:
        print(json.dumps(plan(json.load(sys.stdin), runner), allow_nan=False))
    finally:
        runner.env.close()
