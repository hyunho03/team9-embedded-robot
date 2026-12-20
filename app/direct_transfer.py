"""Continue the settled Direct pickup through the frozen policy's placement landmarks."""

import math

import mujoco
import numpy as np

from check_driver import first_issue
from direct_plan import FRACTION, PERIOD, trajectory


def placement_ik(ik, seed, xyz, low, high, *, roll=None, pitch_weight=.1):
    """Prioritize position while keeping the learned roll and limiting hand tilt."""
    q = seed[:5].copy()
    reference = q.copy()
    if roll is not None:
        reference[4] = roll
    # The three parallel pitch joints set the hand inclination through their
    # sum. A full six-dimensional pose is often unreachable near the far edge.
    damping = np.diag([.006, .006, .006, .006, .060])
    pitch = np.array([0, 1, 1, 1, 0]) * pitch_weight
    for _ in range(42):
        position, _, _ = ik.forward(q)
        mujoco.mj_jacSite(ik.model, ik.data, ik.jac_pos, ik.jac_rot, ik.site)
        jacobian = ik.base @ ik.jac_pos[:, ik.dofs]
        delta = reference - q
        residual = np.r_[xyz-position, damping @ delta, pitch @ delta]
        step = np.linalg.lstsq(np.vstack((jacobian, damping, pitch)), residual, rcond=None)[0]
        q = np.clip(q + step / max(1., np.max(abs(step))/.08), low[:5]+.03, high[:5]-.03)
        if max(abs(step)) < 1e-6:
            break
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite placement IK")
    return q


def preview_transfer(policy, pose, previous, reverse, low, high, steps, limits, tracker):
    """Run the remainder of the task solely inside the existing MuJoCo episode."""
    from advanced_pick_place.success import HOLD_SECONDS, TARGET_XY

    env, ik = policy.env, policy.actor.kinematics
    m, d = env.model, env.data
    targets = policy.actor.targets[4:9, :10].copy()
    if targets.shape != (5, 10) or not np.isfinite(targets).all():
        raise ValueError("Invalid placement landmarks")
    if reverse:
        targets[:, 3:6] *= -1
    jaw = previous[5]
    jaws = env._fixed_geoms | env._moving_geoms
    steep = -targets[0, 8] > math.sin(math.radians(60))
    ramp = .15 if steep else .5
    wrist_start = previous[4]
    stages = {}
    info = None
    sample = None

    def advance(stage, goal):
        nonlocal previous, info, sample
        times, commands = trajectory(previous, goal, FRACTION * limits, ramp=ramp)
        if stage == "seat":
            # Take up the small roll of a tilted cube as it settles on its face.
            count = math.ceil(max(abs(goal-previous)/(PERIOD*FRACTION*limits))) + 2
            commands = np.linspace(previous, goal, count+1)[1:]
            times = np.arange(1, count+1)*PERIOD
        if np.any(abs(commands[:, 4]-wrist_start) >= math.pi/2):
            raise ValueError(f"{stage}: wrist branch change")
        if stage == "withdraw":
            hold = math.ceil(HOLD_SECONDS / PERIOD) + 1
            commands = np.vstack((commands, np.tile(goal, (hold, 1))))
            times = np.arange(1, len(commands)+1) * PERIOD
        issue = first_issue(times, commands, previous, low, high, steps, 30, limits)
        if issue:
            raise ValueError(f"{stage}: driver check failed: {issue}")
        stages[stage] = {}
        last_command = previous
        for command in commands:
            if np.any(abs(command-env.joint_positions) > steps):
                raise ValueError(f"{stage}: simulated following error")
            for index in range(1, env.frame_skip+1):
                # Keep the 20 Hz waypoints. Interpolate actuator references
                # at 2 ms to avoid the contact impulses of a staircase signal.
                d.ctrl[env.actuator_ids] = last_command + (command-last_command)*index/env.frame_skip
                prior = d.time
                mujoco.mj_step2(m, d)
                mujoco.mj_step1(m, d)
                if d.time <= prior or not env._finite_physics():
                    raise ValueError(f"{stage}: invalid dynamics")
                sample = env.measure()
                for contact in d.contact:
                    if contact.dist <= 0 and env._floor_geom_id in contact.geom and (
                            contact.geom1 in jaws or contact.geom2 in jaws):
                        raise ValueError(f"{stage}: jaw touches board")
                info = tracker.update(dict(sample, sim_time=d.time), env.physics_dt)
                if ("drop" in info["events"]) or (info["terminated"] and not info["success"]):
                    raise ValueError(f"{stage}: {info['reason'] or 'drop'} at {d.time:.3f}s")
                if info["success"]:
                    stages[stage].update(end_s=round(d.time, 3),
                                         wrist_deg=round(math.degrees(env.control_targets[4]), 4))
                    return True
            last_command = command
            if stage == "lower" and "setdown" in info["event_times"]:
                break
        previous = last_command
        stages[stage].update(end_s=round(d.time, 3), wrist_deg=round(math.degrees(previous[4]), 4))
        return False

    # Begin rotating toward the policy's placement roll during transport.
    # Never switch the pair of fingers selected at pickup.
    carry, lower, setdown, release, withdraw = targets
    roll = ik.solve(setdown[:9], previous[:5])[4]
    xyz = carry[:3].copy()
    if steep:
        # Reserve space for the forward rotation onto the cube's bottom face.
        xyz[0] = TARGET_XY[0] - .005
    carry_q = placement_ik(ik, previous, xyz, low, high, roll=roll,
                           pitch_weight=.035 if steep else .025)
    advance("carry", np.r_[carry_q, jaw])
    # Combine lowering and touchdown. The lower bound is a search limit.
    # Stop as soon as the task evaluator detects supported placement.
    xyz[2] = setdown[2] - (lower[2]-setdown[2])
    xyz[2] = min(xyz[2], .002)
    advance("lower", np.r_[placement_ik(ik, previous, xyz, low, high), jaw])
    if info["phase"] != "release":
        raise ValueError(f"setdown: no supported placement at {d.time:.3f}s")
    if steep:
        position, _, _ = ik.forward(previous[:5])
        seat = placement_ik(ik, previous, position+[-.002, 0., -.0004], low, high)
        advance("seat", np.r_[seat, jaw])
    position, normal, _ = ik.forward(previous[:5])
    offset = -normal * .006
    offset[2] = .004 if steep else .006
    if steep:
        offset[0] -= .004
    open_q = placement_ik(ik, previous, position+offset, low, high)
    advance("release", np.r_[open_q, release[9]])
    position, _, _ = ik.forward(previous[:5])
    away = placement_ik(ik, previous, position+[0., 0., .015], low, high)
    if not advance("withdraw", np.r_[away, withdraw[9]]):
        raise ValueError(f"no stable release: {info['phase']} at {d.time:.3f}s")
    return dict(success=True, event_times=info["event_times"], hold_time=info["hold_time"],
                reason=info["reason"], end_s=round(d.time, 3),
                final_xy_mm=(1000*sample["cube_pos"][:2]).round(3).tolist(), stages=stages)
