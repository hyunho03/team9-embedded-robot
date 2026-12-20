"""Kinematic planning for a continuous, open-gripper approach."""
import math

import mujoco
import numpy as np

import direct_plan
import pose_cycle as cycle
import ruler


PREGRASP_DWELL = 40
APPROACH_SPEED = 0.50
FINAL_SPEED = 0.20
MAX_Z_ADJUST_MM = 5.0
FIXED_PAD_OUTSET_M = .001


def _unit(vector):
    length = np.linalg.norm(vector)
    if not math.isfinite(length) or length < 1e-6:
        raise ValueError("접근 방향이 특이점에 가깝습니다")
    return vector/length


def _solve(ik, desired, seed, low, high):
    q = ik.solve(desired, seed)
    xyz, normal, distal = ik.forward(q)
    if (not np.isfinite(q).all() or np.any(q < low[:5]) or np.any(q > high[:5])
            or np.linalg.norm(xyz-desired[:3]) > .003
            or np.linalg.norm(normal-desired[3:6]) > .12
            or np.linalg.norm(distal-desired[6:9]) > .12):
        raise ValueError("연속 접근 중 위치·방향 IK 허용 범위 초과")
    return q


def _pads(env, data, angles):
    data.qpos[env.joint_qpos_addresses] = angles
    mujoco.mj_forward(env.model, data)
    return np.array([env.base_rotation.T @ (data.site_xpos[site]-env.base_origin)
                     for site in (env.fixed_pad_site_id, env.moving_pad_site_id)])


def _pregrasp(engine, cube, target, orientation, hover, z_mm):
    env, actor = engine.runner.env, engine.runner.actor
    data = mujoco.MjData(env.model)
    _pads(env, data, hover)
    hand = data.site_xpos[env.grasp_site_id]
    axis = data.site_xmat[env.grasp_site_id].reshape(3, 3)[:, 0]
    open_reach = float((data.site_xpos[env.moving_pad_site_id]-hand) @ axis)
    desired = direct_plan.pickup_targets(actor.targets, cube, orientation == "reversed",
                                         open_reach=open_reach, half_size=env.cube_half_size)[1, :9].copy()
    desired[:2] += target-cube[:2]
    desired[2] += z_mm/1000.0
    # The fixed finger is the datum. Centering the two open pads would shift
    # the cube away from the fixed pad when the movable finger closes.
    axes = np.array([[math.cos(cube[2]), math.sin(cube[2])],
                     [-math.sin(cube[2]), math.cos(cube[2])]])
    face = axes[np.argmax(abs(axes @ desired[3:5]))]
    face = face*np.sign(face @ desired[3:5])
    seed = _solve(actor.kinematics, desired, hover[:5], engine.low, engine.high)
    fixed = _pads(env, data, np.r_[seed, hover[-1]])[0]
    desired[:2] += face*(-env.cube_half_size-FIXED_PAD_OUTSET_M-((fixed[:2]-target) @ face))
    q = _solve(actor.kinematics, desired, seed, engine.low, engine.high)
    return np.r_[q, hover[-1]], face


def _sample_path(ik, start, end, low, high):
    first, start_normal, start_distal = ik.forward(start[:5])
    last, end_normal, end_distal = ik.forward(end[:5])
    if first[2] <= last[2]+.010:
        raise ValueError("READY가 연속 하강에 필요한 높이를 확보하지 못했습니다")
    samples = [start]
    parameters = np.linspace(0., 1., 41)
    for u in parameters[1:-1]:
        # Start descending with XY motion. Finish XY and orient the pads
        # before descending through the last portion of the path.
        mix = min(u/.78, 1.)
        xy_progress = mix*mix*(3.-2.*mix)
        xyz = np.r_[first[:2]+xy_progress*(last[:2]-first[:2]), first[2]+u*(last[2]-first[2])]
        normal = _unit((1.-xy_progress)*start_normal+xy_progress*end_normal)
        distal = (1.-xy_progress)*start_distal+xy_progress*end_distal
        distal = _unit(distal-normal*(normal @ distal))
        q = _solve(ik, np.r_[xyz, normal, distal], samples[-1][:5], low, high)
        samples.append(np.r_[q, end[-1]])
    return np.vstack((*samples, end))


def _time_path(samples, speeds, steps):
    """Retiming with an eased launch and reduced speed in the final quarter."""
    n = len(samples)-1
    midpoint = (np.arange(n)+.5)/n
    near = np.clip((midpoint-.60)/.18, 0., 1.)
    near = near*near*(3.-2.*near)
    ramp = np.minimum(1., np.sqrt(np.minimum(midpoint, 1.-midpoint)/.12))
    fractions = (APPROACH_SPEED+(FINAL_SPEED-APPROACH_SPEED)*near)*ramp
    cap = np.minimum(speeds*fractions[:, None], steps/cycle.PERIOD)
    delta = np.max(np.abs(np.diff(samples, axis=0))/cap, axis=1)
    times = np.r_[0., np.cumsum(np.maximum(delta, .001))]
    # Stretch uniformly to an integer number of command ticks.
    count = math.ceil(times[-1]/cycle.PERIOD)
    ticks = np.linspace(0., times[-1], count+1)
    slow_index = int(np.searchsorted(midpoint, .78))
    slow_from = int(np.searchsorted(ticks[:-1], times[slow_index]))
    rows = np.column_stack([np.interp(ticks[1:], times, axis) for axis in samples.T])
    return rows, slow_from


def approach(engine, start, ready, home, cube, target, z_mm, *, height_error_mm=0., check=None,
             approach_targets=None):
    """Plan a separate PREGRASP movement. A caller must screen all commands."""
    if not math.isfinite(z_mm) or abs(z_mm) > MAX_Z_ADJUST_MM:
        raise ValueError(f"Z 보정은 ±{MAX_Z_ADJUST_MM:g} mm 범위에서 지정하세요")
    if not 0. <= height_error_mm <= 25.:
        raise ValueError("모델과 실물 사이 높이 보상은 0~25 mm 범위에서 지정하세요")
    start = np.asarray(start, dtype=float)
    cube = np.asarray(cube, dtype=float)
    target = np.asarray(target, dtype=float)
    cycle.check_start(list(start), engine.low, engine.high, departure_home=home)
    opening = cycle.opening_goal(start, False)
    ready = np.asarray(cycle.reference(ready, engine.low, engine.high, "READY", opening))
    env = engine.runner.env
    if approach_targets is None:
        env.initial_joint_positions = ready.copy()
        env.reset(seed=0, options={"cube_pose": cube})
        approach_targets = cycle.approach_targets
    elif check is None:
        raise ValueError("카메라 접근 경로에는 기하 검사가 필요합니다")
    ready_rows = cycle.segment(start, ready, engine.speeds, True, cycle.BIAS)
    failures = []
    for orientation, hover in approach_targets(engine, ready, cube, target):
        try:
            ik = engine.runner.actor.kinematics
            goal, face = _pregrasp(engine, cube, target, orientation, hover, height_error_mm+z_mm)
            nominal = _sample_path(ik, ready, goal, engine.low, engine.high)
            if np.max(abs(nominal[:, 4]-start[4])) >= math.pi/2:
                raise ValueError("연속 접근 손목 회전 90도 이상")
            commands = nominal.copy()
            commands[:, cycle.ELBOW] -= cycle.BIAS
            rows, slow_from = _time_path(commands, engine.speeds, engine.steps)
            pads = _pads(env, mujoco.MjData(env.model), goal)
            spread = (pads[:, :2]-target) @ face
            if spread[0] >= -env.cube_half_size or spread[1] <= env.cube_half_size:
                raise ValueError("열린 패드가 보정된 큐브 양면을 감싸지 못했습니다")
            xyz = ik.forward(goal[:5])[0]
            legs = [
                dict(name="READY", goal=ready.tolist(),
                     commands=np.vstack((ready_rows, np.tile(ready_rows[-1], (cycle.dwell_ticks("READY"), 1)))).tolist()),
                dict(name="PREGRASP", goal=goal.tolist(),
                     commands=np.vstack((rows, np.tile(rows[-1], (PREGRASP_DWELL, 1)))).tolist()),
            ]
            result = dict(legs=legs, reference=goal.tolist(), orientation=orientation,
                          duration_s=sum(len(leg["commands"]) for leg in legs)*cycle.PERIOD,
                          via=ik.forward(nominal[31, :5])[0].tolist(),
                          grasp_mm=[float(x) for x in (1000.*xyz)],
                          z_above_board_mm=float(1000.*(xyz[2]-env.surface_z)),
                          z_adjust_mm=float(z_mm),
                          height_error_mm=float(height_error_mm),
                          pad_span_mm=[float(x) for x in (1000.*spread)],
                          path_speed=APPROACH_SPEED, final_speed=FINAL_SPEED, slow_from=slow_from)
            if check is not None:
                check(result)
            return result
        except ValueError as exc:
            failures.append(f"{orientation}: {exc}")
    raise ValueError(" / ".join(failures) or "연속 접근 후보 없음")
