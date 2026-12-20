"""P2 fixed HOME round trip, or a separate measured-start move to HOME only.

The empty jaw opens on the way to READY and stays open. Default: offline geometry check, no ROS.
Physics replay is opt-in and never part of motor execution.
No policy, driver, calibration or existing preparation file is overwritten.
"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import direct_run as direct
import ruler
from elbow_correction import ELBOW, TICK, SETTLE_TOLERANCE, WINDOW
from fix6_motion import HOLD_AT, SLOW_FROM, STALL_S, advance, interpolate
from robot_io import JOINTS, RobotIO, _numbers

ROOT, CONFIG = ruler.ROOT, ruler.CONFIG
STAGES = ("READY", "HOVER", "BACK_READY", "HOME")
TEACH_STAGES = ("READY", "HOVER", "LOWER")
HOVER_STAGES = ("READY", "HOVER")
APPROACH_OPEN = .55
# The mark stays at X=280. Observed X=270 at zero offset, Y unchanged.
TEACH_OFFSET_MM = (10., 0.)
CALIBRATION_SECONDS = 60
HOME_TOL = .02
# motion_001 AdvancedEnv._released_angle. This is a model classification,
# not a sensor indicating whether the jaws are empty.
RELEASED_RAD = .31
HOME_BIAS = math.floor(HOME_TOL / TICK) * TICK
# Total HOME trim stays inside the existing open-jaw settlement band.
HOME_EXTRA_TICKS = math.floor((SETTLE_TOLERANCE - HOME_BIAS) / TICK)
PERIOD = direct.PERIOD
PATH_SPEED = .50  # Fraction of the unchanged baseline driver limits.
# This round trip has its own board clearance. Do not change the P2 camera mode.
FLOOR_THRESHOLD_MM = 19.0
CUBE_THRESHOLD_MM = 12.0
# Keep two encoder ticks in reserve for persistent HOVER sag only.
HOVER_EXTRA_TICKS = 2
BIAS = SETTLE_TOLERANCE - HOVER_EXTRA_TICKS*TICK
DWELL = {"READY": 10, "HOVER": 40, "LOWER": 16, "BACK_READY": 16, "HOME": 16}
# RobotIO.hold_settled waits for the writer and acknowledgement before observation.
HANDOFF_S = .05 + .12 + direct.POST_HOLD_SECONDS


def dwell_ticks(stage):
    """READY gets 0.5 s at 20 Hz. A standalone HOME keeps its own dwell."""
    return DWELL[stage]


def motion_limit_s(plan):
    """The two calibration routes get the extended budget. HOME stays independent."""
    stages = tuple(leg["name"] for leg in plan["legs"])
    return CALIBRATION_SECONDS if stages in (STAGES, TEACH_STAGES, HOVER_STAGES) else direct.TRIAL_SECONDS


def reference(q, low, high, label, opening=APPROACH_OPEN):
    try:
        ruler.posture(q, low, high)
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc
    if not ruler.OPEN - SETTLE_TOLERANCE <= q[-1] <= APPROACH_OPEN + TICK:
        raise ValueError(f"{label}: 집게 {q[-1]:.6f} rad, 열린 범위 "
                         f"{ruler.OPEN-SETTLE_TOLERANCE:g}~{APPROACH_OPEN + TICK:g} rad 밖")
    goal = list(q[:5]) + [opening]
    ruler.posture(goal, low, high)
    return goal


def opening_goal(start, to_home):
    # Do not command a close for a previous target rounded up by one encoder tick.
    return max(ruler.OPEN if to_home else APPROACH_OPEN, start[-1])


def check_start(q, low, high, *, departure_home):
    """Preserve the measured jaw position for path interpolation and clearance."""
    try:
        ruler.posture(q, low, high)
    except ValueError as exc:
        raise ValueError(f"START: {exc}") from exc
    if q[-1] > APPROACH_OPEN + TICK:
        raise ValueError(f"START: 집게 {q[-1]:.6f} rad가 열림 목표 {APPROACH_OPEN:g} rad 초과. 닫기 금지")
    if departure_home is not None:
        # Only an approach from the recorded arm pose may open from a smaller
        # angle. READY settlement still requires all six measured axes.
        near(q[:5], departure_home[:5], HOME_TOL, "HOME 불일치. 먼저 cube_home 실행", names=JOINTS[:5])
    elif q[-1] < RELEASED_RAD:
        raise ValueError(f"START: 집게 {q[-1]:.6f} rad. HOME은 빈 집게 "
                         f"{RELEASED_RAD:g}~{APPROACH_OPEN + TICK:g} rad에서 열기만 가능")


def near(q, target, tol, label, *, names=JOINTS):
    for name, a, b in zip(names, q, target, strict=True):
        if not abs(a-b) <= tol:
            raise ValueError(f"{label}: {name} 편차 {a-b:+.6f} rad, 한계 {tol:g}")


def require_clearance(floor_mm, cube_mm, stage):
    if not (FLOOR_THRESHOLD_MM <= floor_mm < math.inf and CUBE_THRESHOLD_MM <= cube_mm < math.inf):
        raise ValueError(f"{stage} 여유 부족: 작업판 {floor_mm:.3f} mm (최소 {FLOOR_THRESHOLD_MM:.2f} mm), "
                         f"큐브 {cube_mm:.3f} mm (최소 {CUBE_THRESHOLD_MM:.2f} mm)")


def check_elbow_rise(stage, measured, start, command):
    """Check excess rise against the applicable reference in both simulation and live control."""
    if stage == "BACK_READY":
        return 0.
    if stage == "HOME":
        reference_angle = max(start, command)
    elif stage in ("READY", "HOVER", "LOWER"):
        reference_angle = start
    else:
        raise ValueError(f"알 수 없는 이동 구간 {stage}")
    excess = measured - reference_angle
    if not math.isfinite(excess) or excess > ruler.RISE_LIMIT:
        raise RuntimeError(f"{stage} 팔꿈치 추가 상승 {excess:.6f} rad 초과 "
                           f"(기준 {reference_angle:.6f}, 한계 {ruler.RISE_LIMIT:g})")
    return max(0., float(excess))


class HomeTrim:
    """One bounded correction at the elbow endpoint, shared by replay and live control."""
    def __init__(self, goal):
        self.goal = goal[ELBOW]
        self.stamp = None
        self.count = self.ticks = 0

    def apply(self, command, measured, stamp):
        # The other axes may still be moving. Never change the elbow ramp.
        if command[ELBOW] != self.goal - HOME_BIAS:
            return command
        if stamp != self.stamp:
            self.stamp = stamp
            error = measured[ELBOW] - self.goal
            self.count = self.count + 1 if error > HOME_TOL - 2*TICK else 0
            if self.count >= 3 and self.ticks < HOME_EXTRA_TICKS:
                self.ticks += 1
        adjusted = command.copy()
        adjusted[ELBOW] -= self.ticks*TICK
        return adjusted


def hover_options(goal, end):
    """Finite set of stationary commands. Keep even the rounded endpoint in band."""
    options = [list(end)]
    for n in range(1, HOVER_EXTRA_TICKS+1):
        q = list(end)
        q[ELBOW] -= n*TICK
        rounded = round(q[ELBOW]/TICK)*TICK
        if max(abs(x-goal[ELBOW]) for x in (q[ELBOW], rounded)) > SETTLE_TOLERANCE+1e-12:
            break
        options.append(q)
    return options


class HoverTrim:
    """Correct small, stable positive residuals only during the existing HOVER dwell."""
    def __init__(self, goal, end):
        self.goal = goal
        self.options = hover_options(goal, end)
        self.ticks = 0
        self.errors = []
        self.stamp = None

    def apply(self, measured, stamp, dwell_left):
        # Let the arm settle first. Leave at least 0.30 s for fresh checks and hold.
        available = len(self.options)-1-self.ticks
        if (not available or stamp == self.stamp or dwell_left < 7
                or dwell_left > dwell_ticks("HOVER")-10):
            return self.options[self.ticks]
        self.stamp = stamp
        error = measured[ELBOW]-self.goal[ELBOW]
        if (not SETTLE_TOLERANCE < error <= SETTLE_TOLERANCE+available*TICK
                or any(abs(a-b) > SETTLE_TOLERANCE for i, (a, b) in
                       enumerate(zip(measured, self.goal, strict=True)) if i != ELBOW)):
            self.errors.clear()
        else:
            self.errors.append(error)
            self.errors = self.errors[-WINDOW:]
            if len(self.errors) == WINDOW and max(self.errors)-min(self.errors) <= TICK+1e-12:
                self.ticks += 1
                self.errors.clear()
        return self.options[self.ticks]


def screen(env, engine, traces):
    import direct_plan as dp

    floor, gap, _ = dp.clearance(env, traces, engine.low, engine.high)
    require_clearance(floor*1000, gap*1000, "경로")
    return float(floor*1000), float(gap*1000)


def segment(source, target, speeds, first, bias):
    """Continuous command at each stop. No re-arming or elbow launch at READY."""
    import numpy as np
    import direct_plan as dp

    end = np.array(target, dtype=float)
    end[ELBOW] -= bias
    times, rows = dp.trajectory(source, end, PATH_SPEED*speeds)
    # At initial torque engagement, take up sag only toward the screened
    # endpoint. No overshoot. The original lift-off envelope still applies.
    if first and source[ELBOW] > end[ELBOW]:
        rows[:, ELBOW] = np.maximum(end[ELBOW], source[ELBOW] - PATH_SPEED*speeds[ELBOW]*times)
    return rows


def screen_path(engine, legs):
    """Check driver limits and swept geometry without integrating dynamics."""
    import numpy as np
    import direct_plan as dp

    env = engine.runner.env
    start = env.initial_joint_positions.copy()
    paths = [np.array(part["commands"]) for part in legs]
    commands = np.vstack(paths)
    times = np.arange(1, len(commands)+1)*PERIOD
    issue = dp.first_issue(times, commands, start, engine.low, engine.high,
                           engine.steps, 30, engine.speeds)
    if issue:
        raise ValueError(f"드라이버 추종 한계 {issue}")
    path = np.vstack((start, commands))
    subdivisions = max(1, math.ceil(np.abs(np.diff(path, axis=0)).max()/.004))
    dense = np.linspace(path[:-1], path[1:], subdivisions, endpoint=False, axis=1).reshape(-1, 6)
    rounded = np.rint(path/TICK)*TICK
    nominal = dense.copy()
    nominal[:, ELBOW] += BIAS
    traces = {"path": np.vstack((dense, path[-1])), "nominal": nominal, "ticks": rounded}
    # Include each possible HOVER trim and the transition to BACK_READY or LOWER.
    for i, leg in enumerate(legs):
        if leg["name"] != "HOVER":
            continue
        end = paths[i][-1]
        resume = paths[i+1][0] if i+1 < len(paths) else end
        for n, option in enumerate(hover_options(leg["goal"], end)[1:], 1):
            variant = np.vstack((np.linspace(end, option, 3), np.linspace(option, resume, 4)))
            traces[f"hover_trim_{n}"] = variant
            traces[f"hover_ticks_{n}"] = np.rint(variant/TICK)*TICK
    # Screen all possible trim levels over the entire moving wrist path, even
    # if only one of the load models actually needs a correction.
    if legs[-1]["name"] == "HOME":
        home_rows = dense[-len(paths[-1])*subdivisions:]
        plateau = home_rows[home_rows[:, ELBOW] == paths[-1][-1, ELBOW]]
        for n in range(1, HOME_EXTRA_TICKS+1):
            variant = plateau.copy()
            variant[:, ELBOW] -= n*TICK
            traces[f"home_trim_{n}"] = variant
            traces[f"home_ticks_{n}"] = np.rint(variant/TICK)*TICK
    floor, gap = screen(env, engine, traces)
    return dict(physics=False, floor_mm=floor, cube_mm=gap, duration_s=len(commands)*PERIOD)


def simulate(engine, cube, legs, geometry):
    """Optional unpowered diagnostic. Replay all three load models."""
    import mujoco
    import numpy as np
    import direct_plan as dp

    env = engine.runner.env
    start = env.initial_joint_positions.copy()
    paths = [np.array(part["commands"]) for part in legs]
    limits = [(geometry["floor_mm"], geometry["cube_mm"])]
    # The full replay below already includes the one-period delay and both
    # startup plants. Retain their 2 ms clearance samples without a second replay.
    startup_frames = 1 + round(1.5/PERIOD)
    peaks = {"READY": 0., "HOVER": 0., "HOME": 0., "BACK_READY": 0.}
    m, d = env.model, env.data
    motor = env.actuator_ids[ELBOW]
    gain, bias = m.actuator_gainprm[motor].copy(), m.actuator_biasprm[motor].copy()
    try:
        for plant in (None, *dp.START_MODELS):
            if plant:
                kp, kv = plant
                m.actuator_gainprm[motor, 0] = kp
                m.actuator_biasprm[motor, 1:3] = [-kp, -kv]
            env.reset(seed=0, options={"cube_pose": cube})
            trace = [start]
            startup = [start]
            for index, (leg, rows) in enumerate(zip(legs, paths)):
                stage = leg["name"]
                baseline = trace[-1][ELBOW] if stage == "HOME" else start[ELBOW]
                trim = HomeTrim(leg["goal"]) if stage == "HOME" else None
                hover = HoverTrim(leg["goal"], rows[-1]) if stage == "HOVER" else None
                for frame, cmd in enumerate([start, *rows] if index == 0 else rows):
                    initial = index == 0 and frame < startup_frames
                    ref = baseline
                    if trim is not None and not (index == 0 and frame == 0):
                        ref = min(trim.goal, cmd[ELBOW] + HOME_BIAS)
                        cmd = trim.apply(cmd, env.joint_positions, frame)
                        if abs(cmd[ELBOW]-env.joint_positions[ELBOW]) >= HOLD_AT:
                            raise ValueError("HOME 모의 팔꿈치 추종 한계 초과")
                    if hover is not None and len(rows)-frame <= dwell_ticks(stage):
                        cmd = np.asarray(hover.apply(env.joint_positions, frame, len(rows)-frame))
                        if abs(cmd[ELBOW]-env.joint_positions[ELBOW]) >= HOLD_AT:
                            raise ValueError("HOVER 모의 팔꿈치 추종 한계 초과")
                    if np.any(abs(cmd-env.joint_positions) > engine.steps):
                        raise ValueError(f"{leg['name']} 모의 추종 한계 초과")
                    d.ctrl[env.actuator_ids] = np.rint(cmd/TICK)*TICK
                    for _ in range(env.frame_skip):
                        mujoco.mj_step(m, d)
                        if initial:
                            startup.append(env.joint_positions.copy())
                        try:
                            rise = check_elbow_rise(stage, env.joint_positions[ELBOW], baseline, ref)
                        except RuntimeError as exc:
                            raise ValueError(f"모의 {exc}") from exc
                        peaks[stage] = max(peaks[stage], rise)
                        if d.ncon:
                            contact = env._measure_contacts(d.xpos[env._cube_body_id],
                                                            d.xmat[env._cube_body_id].reshape(3, 3))
                            if contact[4] or contact[5]:
                                raise ValueError(f"{leg['name']} 모의 접촉 감지")
                    trace.append(env.joint_positions.copy())
                for q in trace[-3:]:
                    near(q, leg["goal"], SETTLE_TOLERANCE, leg["name"]+" 모의 정착")
            env.reset(seed=0, options={"cube_pose": cube})
            limits.append(screen(env, engine, {"startup": np.asarray(startup),
                                               "dynamics": np.asarray(trace)}))
    finally:
        m.actuator_gainprm[motor] = gain
        m.actuator_biasprm[motor] = bias
    floor, gap = map(min, zip(*limits))
    require_clearance(floor, gap, "초기")
    return dict(physics=True, floor_mm=floor, cube_mm=gap, rise_rad=max(peaks["READY"], peaks["HOVER"]),
                home_excess_rad=peaks["HOME"], duration_s=geometry["duration_s"])


def build_legs(engine, start, cube, stages, goals, *, physics):
    import numpy as np

    prev = np.asarray(start, dtype=float)
    legs = []
    for i, (name, goal) in enumerate(zip(stages, goals, strict=True)):
        if abs(goal[4]-prev[4]) >= math.pi/2 or abs(goal[4]-start[4]) >= math.pi/2:
            raise ValueError(f"{name} 손목 회전 90도 이상")
        bias = HOME_BIAS if name == "HOME" else BIAS
        rows = segment(prev, goal, engine.speeds, i == 0, bias)
        prev = rows[-1].copy()
        rows = np.vstack((rows, np.tile(prev, (dwell_ticks(name), 1))))
        legs.append(dict(name=name, goal=goal, commands=rows.tolist()))
    env = engine.runner.env
    env.initial_joint_positions = np.asarray(start, dtype=float)
    env.reset(seed=0, options={"cube_pose": cube})
    summary = screen_path(engine, legs)
    if physics:
        summary = simulate(engine, cube, legs, summary)
    return dict(start=start, legs=legs, summary=summary)


def approach_targets(engine, ready, cube, target):
    """Keep the policy's original jaw input and use only its five arm axes."""
    policy_ready = ready.copy()
    policy_ready[-1] = ruler.OPEN
    for orientation, hover, _, _ in ruler._targets(engine.runner, policy_ready, cube, target,
                                                   engine.low, engine.high, None):
        wide = hover.copy()
        wide[-1] = ready[-1]
        ruler.posture(wide.tolist(), engine.low, engine.high)
        yield orientation, wide


def teach_targets(engine, cube, target, orientation, hover):
    """Solve the two policy landmarks. Only the first can become a motor goal."""
    import mujoco
    import numpy as np
    import direct_plan as dp

    runner = engine.runner
    env, ik = runner.env, runner.actor.kinematics
    data = mujoco.MjData(env.model)
    data.qpos[env.joint_qpos_addresses] = hover
    mujoco.mj_forward(env.model, data)
    axis = data.site_xmat[env.grasp_site_id].reshape(3, 3)[:, 0]
    reach = (data.site_xpos[env.moving_pad_site_id] - data.site_xpos[env.grasp_site_id]) @ axis
    poses = dp.pickup_targets(runner.actor.targets, cube, orientation == "reversed",
                              open_reach=float(reach), half_size=env.cube_half_size)
    poses[:2, :2] += target - cube[:2]
    previous = hover[:5]
    goals = []
    for desired in poses[:2]:
        angles = ik.solve(desired[:9], previous)
        xyz, normal, distal = ik.forward(angles)
        if (not np.isfinite(np.r_[angles, xyz, normal, distal]).all()
                or np.linalg.norm(xyz-desired[:3]) > .003
                or np.linalg.norm(normal-desired[3:6]) > .10
                or np.linalg.norm(distal-desired[6:9]) > .10
                or abs(angles[4]-hover[4]) >= math.pi/2):
            raise ValueError("교시 기준점 IK 또는 손목 방향 불일치")
        goals.append(np.r_[angles, hover[-1]].tolist())
        previous = angles
    lower, reference_only = goals
    ruler.posture(lower, engine.low, engine.high)
    hover_xyz = ik.forward(hover[:5])[0]
    drop = hover_xyz - ik.forward(np.asarray(lower[:5]))[0]
    if np.linalg.norm(drop[:2]) > .003 or not .022 <= drop[2] <= .028:
        raise ValueError("LOWER는 동일 XY에서 약 25 mm만 하강 가능")
    return lower, reference_only


def plan(engine, ready, home, actual, point, offset, *, to_home=False, physics=False,
         teach_stop=False, teach_hover=False):
    import numpy as np
    from fix7_geometry import landmarks

    teaching = teach_stop or teach_hover
    if teaching and (to_home or physics or home is None or list(point) != [280., 0.] or (teach_stop and teach_hover)):
        raise ValueError("교시 중간 정지는 고정점 (280, 0)과 HOME·READY 기록 필요")
    env = engine.runner.env
    cube, target = map(np.asarray, ruler.coordinates(point, offset))
    result = dict(home=home, low=engine.low.tolist(), high=engine.high.tolist())
    opening = APPROACH_OPEN
    if home is not None:
        start = list(_numbers(home if actual is None else actual, 6, "start"))
        opening = opening_goal(start, to_home)
        end = reference(home, engine.low, engine.high, "HOME", opening)
    if to_home:
        if actual is None or home is None:
            raise ValueError("HOME 단독 이동에는 실측 출발각과 HOME ZIP 필요")
        check_start(start, engine.low, engine.high, departure_home=None)
        result.update(build_legs(engine, start, cube, ("HOME",), (end,), physics=physics))
        return result
    goal_ready = reference(ready, engine.low, engine.high, "READY", opening)
    q = np.asarray(goal_ready)
    env.initial_joint_positions = q.copy()
    env.reset(seed=0, options={"cube_pose": cube})
    floor, gap = screen(env, engine, {"READY": q[None]})
    result.update(ready=ready, ready_floor_mm=floor, ready_cube_mm=gap,
                  ready_grasp_mm=landmarks(env, goal_ready)["grasp"])
    if home is None:
        if actual is not None:
            raise ValueError("왕복에는 HOME ZIP 필요")
        return result
    check_start(start, engine.low, engine.high, departure_home=home)
    if max(abs(a-b) for a,b in zip(home[:5], ready[:5])) <= SETTLE_TOLERANCE:
        raise ValueError("HOME 과 READY 가 구분되지 않음")
    reasons = []
    for orientation, hover in approach_targets(engine, q, cube, target):
        goals = [goal_ready, hover.tolist(), goal_ready, end]
        try:
            if teaching:
                lower, ref = teach_targets(engine, cube, target, orientation, hover)
                stages = HOVER_STAGES if teach_hover else TEACH_STAGES
                goals = [goal_ready, hover.tolist()] if teach_hover else [goal_ready, hover.tolist(), lower]
                result.update(build_legs(engine, start, cube, stages, goals, physics=False))
                result.update(teach_stop=True, pregrasp_ref=ref)
            else:
                result.update(build_legs(engine, start, cube, STAGES, goals, physics=physics))
            result.update(orientation=orientation, pad_mm=ruler.pad_reference(landmarks(env, hover.tolist())))
            return result
        except ValueError as exc:
            reasons.append(f"{orientation}: {exc}")
    raise ValueError(" / ".join(reasons))


def from_captures(args, actual=None):
    from make_route import captured_joints
    from direct_plan import APP, PolicyRunner

    mapping = json.loads((CONFIG/"robot.v1.json").read_bytes())
    home, hid = captured_joints(args.home_zip, mapping) if args.home_zip else (None, None)
    ready = None
    if not args.to_home:
        ready, rid = captured_joints(args.ready_zip, mapping)
        if hid == rid:
            raise ValueError("HOME 및 READY 각각 독립적으로 정지 기록 필요")
    runner = PolicyRunner(APP/"motion_001")
    try:
        return plan(ruler.Engine(runner), ready, home, actual, args.point, args.offset,
                    to_home=args.to_home, physics=args.simulate, teach_stop=args.teach_stop,
                    teach_hover=args.teach_hover)
    finally:
        runner.env.close()


def validate(result, actual, robot, profile, *, to_home=False, physics=False, teach_stop=False, teach_hover=False):
    """Validate the worker's complete response again before permitting any motion."""
    if _numbers(result["start"], 6, "start") != tuple(actual):
        raise ValueError("계획 출발점 불일치")
    limits = result["low"], result["high"]
    opening = opening_goal(actual, to_home)
    home = reference(result["home"], *limits, "HOME", opening)
    check_start(actual, *limits, departure_home=None if to_home else result["home"])
    teaching = teach_stop or teach_hover
    if result.get("teach_stop", False) is not teaching or (teaching and (to_home or physics or (teach_stop and teach_hover))):
        raise ValueError("교시 경로와 요청 불일치")
    if to_home:
        stages, goals = ("HOME",), (home,)
    else:
        ready = reference(result["ready"], *limits, "READY", opening)
        if teaching:
            stages = HOVER_STAGES if teach_hover else TEACH_STAGES
            goals = (ready, None) if teach_hover else (ready, None, None)
            ref = _numbers(result["pregrasp_ref"], 6, "pregrasp reference")
            if any(tuple(leg["goal"]) == ref for leg in result["legs"]):
                raise ValueError("비교 전용 파지 직전 자세를 전송할 수 없음")
        else:
            stages, goals = STAGES, (ready, None, ready, home)
    summary = result["summary"]
    require_clearance(summary["floor_mm"], summary["cube_mm"], "HOME" if to_home else "왕복")
    if summary.get("physics") is not physics:
        raise ValueError("요청한 검사 방식과 계획 불일치")
    if physics:
        if not 0 <= summary["home_excess_rad"] <= ruler.RISE_LIMIT:
            raise ValueError("HOME 팔꿈치 추가 상승 한계 초과")
        if not to_home and not 0 <= summary["rise_rad"] <= ruler.RISE_LIMIT:
            raise ValueError("접근 팔꿈치 상승 한계 초과")
    if [leg["name"] for leg in result["legs"]] != list(stages):
        raise ValueError("요청한 구간과 계획 불일치")
    previous = list(actual)
    count = 0
    for index, (leg, expected) in enumerate(zip(result["legs"], goals, strict=True)):
        goal = list(_numbers(leg["goal"], 6, "nominal"))
        if (expected is not None and goal != expected) or goal[-1] != opening:
            raise ValueError("저장된 자세 또는 열린 목표 불일치")
        robot.validate_target(goal)
        ruler.posture(goal, *limits)
        rows = leg["commands"]
        end = goal.copy()
        end[ELBOW] -= HOME_BIAS if leg["name"] == "HOME" else BIAS
        if leg["name"] == "HOME":
            if TICK > min(robot.joints[ELBOW][-1], PERIOD*.5*profile["max_vel_rad_s"][JOINTS[ELBOW]]):
                raise ValueError("HOME 보정 한 눈금이 관절 속도 한계 초과")
            trimmed = end.copy()
            trimmed[ELBOW] -= HOME_EXTRA_TICKS*TICK
            robot.validate_target(trimmed)
            ruler.posture(trimmed, *limits)
        dwell = dwell_ticks(leg["name"])
        if len(rows) <= dwell or rows[-dwell-1:] != [end]*(dwell+1):
            raise ValueError("정착 명령 불일치")
        if leg["name"] == "HOVER":
            cap = min(robot.joints[ELBOW][-1], PERIOD*.5*profile["max_vel_rad_s"][JOINTS[ELBOW]])
            following = result["legs"][index+1:]
            resume = following[0]["commands"][0] if following else end
            for option in hover_options(goal, end)[1:]:
                robot.validate_target(option)
                ruler.posture(option, *limits)
                if max(TICK, abs(resume[ELBOW]-option[ELBOW])) > cap+1e-9:
                    raise ValueError("HOVER 팔꿈치 보정 또는 재출발 속도 초과")
        source_roll = previous[4]
        for row in rows:
            cmd = _numbers(row, 6, "cycle command")
            robot.validate_target(cmd)
            ruler.posture(cmd, *limits)
            if cmd[-1] < previous[-1] or cmd[-1] > opening:
                raise ValueError("집게 닫기 또는 과도한 벌림 금지")
            if max(abs(cmd[4]-r) for r in (actual[4], source_roll)) >= math.pi/2:
                raise ValueError("손목 회전 한계")
            for name, a, b, c, spec in zip(JOINTS, previous, cmd, end, robot.joints):
                cap = min(spec[-1], PERIOD * .5 * profile["max_vel_rad_s"][name])
                if abs(b-a) > cap+1e-9 or not min(a,c)-1e-9 <= b <= max(a,c)+1e-9:
                    raise ValueError(f"{name} 경로 방향 또는 속도 오류")
            previous = cmd
        count += len(rows)
    if summary["duration_s"] != count*PERIOD or count*PERIOD + 2 >= motion_limit_s(result):
        raise ValueError("왕복 시간 한계 초과")


def hover_console():
    """Accept only a new empty line from the interactive Jetson terminal."""
    import select
    import termios

    fd = sys.stdin.fileno()
    if not os.isatty(fd) or not termios.tcgetattr(fd)[3] & termios.ICANON:
        raise RuntimeError("HOVER 대기에는 대화형 터미널 필요")
    poller = select.poll()
    poller.register(fd, select.POLLIN)
    termios.tcflush(fd, termios.TCIFLUSH)
    print("HOVER 정착 완료 · 토크 유지 중. 작업 영역 밖에서 측정하세요.\n"
          "작업 영역이 비면 Enter로 READY 경유 HOME 복귀. Ctrl+C는 복귀 없이 중단.", flush=True)

    def entered():
        events = poller.poll(round(PERIOD*1000))
        if not events:
            return False
        if events[0][1] != select.POLLIN:
            raise EOFError("HOVER 터미널 연결 종료")
        line = os.read(fd, 4096)
        if not line:
            raise EOFError("HOVER 입력 종료")
        if line == b"\n":
            return True
        termios.tcflush(fd, termios.TCIFLUSH)
        print("대기 유지. 복귀하려면 빈 줄에서 Enter를 누르세요.", flush=True)
        return False

    return entered


def wait_at_hover(robot, goal, anchor, check, monitor, record, deadline, state):
    """Keep the publisher connected, but let the driver hold its acknowledged setpoint."""
    state["phase"] = "hover_hold"
    check()
    ack = robot.hold_settled(goal, deadline)
    state["phase"] = "hover_wait"
    started = last = time.monotonic()
    record("hover_wait", hold=ack, joints_rad=anchor)
    entered = hover_console()
    while True:
        resume = entered()
        check()
        robot._check_graph(1)
        q = robot.read(timeout=0.)
        monitor(q, robot.feedback_stamp(), "hover_wait")
        near(q, goal, SETTLE_TOLERANCE, "HOVER")
        near(q, anchor, .012, "HOVER 유지 편차")
        now = time.monotonic()
        state["hover_wait_s"] = now-started
        if now-last > robot.max_age:
            raise TimeoutError("HOVER 감시 주기 초과")
        last = now
        if resume:
            break
    # Require a new sample after Enter. A disconnect never authorizes return.
    state["phase"] = "hover_resume"
    q = ruler.session.fresh_start(robot, time.monotonic()+robot.max_age)
    monitor(q, robot.feedback_stamp(), "hover_resume")
    check()
    near(q, goal, SETTLE_TOLERANCE, "HOVER 복귀 전")
    direct.validate_start_unchanged(anchor, q)
    record("hover_resume", joints_rad=q, wait_s=state["hover_wait_s"])
    return state["hover_wait_s"]


def follow_legs(robot, result, check, record, deadline, state):
    """Pace the moving rows only. Keep all dwell samples and the final handoff."""
    start = result["start"]
    previous = start
    due = time.monotonic()
    stamp = pace_stamp = None
    later = sum(len(leg["commands"]) for leg in result["legs"])

    def feedback(q, tick, source):
        nonlocal stamp
        state.update(joints_rad=_numbers(q, 6, "feedback"), sample_source=source,
                     feedback_stamp_ns=tick if type(tick) is int else None, feedback_age_s=None)
        age = robot.feedback_age()
        if (type(tick) is not int or tick <= 0 or (stamp is not None and tick < stamp)
                or not 0 <= age <= robot.max_age):
            raise RuntimeError("잘못된 관절 피드백")
        state["feedback_age_s"] = age
        ruler.posture(q, result["low"], result["high"])
        state["elbow_reference_rad"] = max(baseline, issued_ref)
        check_elbow_rise(name, q[ELBOW], baseline, issued_ref)
        stamp = tick

    def tracking(command, q):
        error = command[ELBOW] - q[ELBOW]
        if abs(error) >= HOLD_AT:
            raise RuntimeError(f"팔꿈치 추종 한계 초과 ({error:+.6f} rad)")

    for index, leg in enumerate(result["legs"]):
        name, goal, rows = leg["name"], leg["goal"], leg["commands"]
        # Only BACK_READY's settled measurement may replace the original
        # measured start as the entry angle of the final HOME leg.
        baseline = state["joints_rad"][ELBOW] if name == "HOME" and index else start[ELBOW]
        issued_ref = baseline
        trim = HomeTrim(goal) if name == "HOME" else None
        hover = HoverTrim(goal, rows[-1]) if name == "HOVER" else None
        later -= len(rows)
        dwell = dwell_ticks(name)
        # Preserve the elbow bias at stage boundaries, including on the return.
        path = [previous, *rows[:-dwell]]
        end = len(path)-1
        progress = 0.
        settled = slowed = 0
        stalled_since = None
        state.update(stage=name, goal_rad=goal, progress=0., total_steps=end,
                     phase="stage", fraction=None, ahead_error_rad=None, stalled_s=0.,
                     hover_extra_ticks=0, settled_samples=0)
        print(name, flush=True)
        record("stage", name=name, goal_rad=goal, total_steps=end)
        while progress < end or dwell:
            moving = progress < end
            state.update(phase="wait", command_rad=None, dwell_left=dwell,
                         fraction=None, ahead_error_rad=None, sample_source="last",
                         selection_stamp_ns=None, selection_elbow_rad=None)
            direct.wait_until(due, deadline)
            state["phase"] = "move" if moving else "dwell"
            last_tick = stamp
            q = robot.read(timeout=0.)
            tick = robot.feedback_stamp()
            feedback(q, tick, "selection")
            state.update(selection_stamp_ns=tick, selection_elbow_rad=q[ELBOW])
            now = time.monotonic()
            if moving:
                ahead = interpolate(path, min(end, progress+1.))
                state["ahead_error_rad"] = ahead[ELBOW]-q[ELBOW]
                if tick == pace_stamp:
                    upcoming, fraction = progress, 0.
                else:
                    upcoming, fraction = advance(path, progress, q)
                command = interpolate(path, upcoming)
                if fraction < .05:
                    if stalled_since is None:
                        stalled_since = now
                else:
                    stalled_since = None
            else:
                command, upcoming, fraction = path[-1], progress, None
                stalled_since = None
            pace_stamp = tick
            changed = False
            if trim is not None:
                next_ref = min(trim.goal, command[ELBOW] + HOME_BIAS)
                before = trim.ticks
                command = trim.apply(command, q, tick)
                changed = trim.ticks != before
                state["home_extra_ticks"] = trim.ticks
                if trim.ticks and abs(command[ELBOW]-previous[ELBOW]) > TICK+1e-9:
                    raise RuntimeError("HOME 보정 속도 초과")
            if hover is not None and not moving:
                before = hover.ticks
                command = hover.apply(q, tick, dwell)
                changed = hover.ticks != before
                state["hover_extra_ticks"] = hover.ticks
                if abs(command[ELBOW]-previous[ELBOW]) > TICK+1e-9:
                    raise RuntimeError("HOVER 보정 속도 초과")
            if changed:
                settled = 0
            stalled = 0. if stalled_since is None else now-stalled_since+PERIOD
            state.update(command_rad=command, fraction=fraction, stalled_s=stalled)
            tracking(command, q)
            if stalled >= STALL_S:
                raise TimeoutError("fix6 팔꿈치 진행 정체")
            dwell_after = dwell if moving else dwell-1
            remaining = later + math.ceil(end-upcoming) + dwell_after
            limit = deadline - remaining*PERIOD - HANDOFF_S

            def guard(current, current_tick):
                nonlocal settled
                feedback(current, current_tick, "before_publish")
                tracking(command, current)
                check()
                if not moving and current_tick != last_tick and not changed:
                    ok = max(abs(a-b) for a,b in zip(current, goal)) <= SETTLE_TOLERANCE
                    if name == "HOME":
                        ok = ok and max(abs(a-b) for a,b in zip(current, goal)) <= HOME_TOL
                    settled = settled+1 if ok else 0
                state["settled_samples"] = settled
                checked_at = time.monotonic()
                if checked_at >= limit:
                    raise TimeoutError("남은 이동 및 HOME 유지 시간 부족")
                if checked_at >= due+PERIOD:
                    raise TimeoutError("명령 주기 초과")

            robot.send(command, before_publish=guard)
            sent = time.monotonic()
            if trim is not None:
                issued_ref = next_ref
            previous, progress = command, upcoming
            state.update(last_sent_rad=previous, progress=progress, phase="sent")
            if sent >= min(due+PERIOD, limit):
                raise TimeoutError("명령 전송 지연")
            due = sent+PERIOD
            dwell = dwell_after
            if changed and hover is not None:
                record("hover_trim", ticks=hover.ticks, goal_rad=goal[ELBOW],
                       measured_rad=q[ELBOW], command_rad=command[ELBOW], feedback_stamp_ns=tick)
            if moving and fraction < 1.:
                slowed += 1
                record("fix6_pace", stage=name, progress=progress, fraction=fraction,
                       ahead_error_rad=state["ahead_error_rad"], elbow_error_rad=command[ELBOW]-q[ELBOW],
                       feedback_stamp_ns=tick, stalled_s=stalled)
        state.update(phase="settle", dwell_left=0)
        if settled < 3:
            errors = [a-b for a,b in zip(state["joints_rad"], goal, strict=True)]
            worst = max(range(len(errors)), key=lambda i: abs(errors[i]))
            raise RuntimeError(f"{name} 정착 실패. {JOINTS[worst]} 편차 {errors[worst]:+.6f} rad, "
                               f"연속 정착 {settled}/3, HOVER 보정 {state['hover_extra_ticks']}틱. 다음 구간 실행 금지")
        q = robot.read(timeout=0.)
        feedback(q, robot.feedback_stamp(), "settle")
        near(q, goal, SETTLE_TOLERANCE, name)
        if name == "HOME":
            near(q, goal, HOME_TOL, "HOME")
        record("arrived", name=name, joints_rad=q, slowed_ticks=slowed,
               hover_extra_ticks=state["hover_extra_ticks"],
               home_extra_ticks=trim.ticks if trim else 0)
        if name == "HOVER" and not result.get("teach_stop"):
            deadline += wait_at_hover(robot, goal, q, check, feedback, record, deadline, state)
            due = time.monotonic()
    return deadline


def log_abort(record, event, exc, **data):
    reason = str(exc) or type(exc).__name__
    try:
        record(event, reason=reason, error_type=type(exc).__name__, **data)
    except (OSError, ValueError, TypeError) as log_error:
        print(f"중단 로그 기록 실패 ({log_error}). {event} {reason} {data}", file=sys.stderr)


def follow(robot, result, check, record):
    """One torque session. Stop before writing diagnostics on any interruption."""
    start = result["start"]
    deadline = time.monotonic()+motion_limit_s(result)
    state = dict(stage="START", phase="check", command_rad=None, last_sent_rad=None)
    try:
        check()
        actual = ruler.session.fresh_start(robot, deadline)
        state.update(joints_rad=actual, feedback_stamp_ns=robot.feedback_stamp())
        direct.validate_start_unchanged(start, actual)
        state["phase"] = "arm"
        actual = robot.arm(checked_start=start, deadline=deadline)
        state.update(joints_rad=actual, feedback_stamp_ns=robot.feedback_stamp())
        direct.validate_start_unchanged(start, actual)
        record("armed", joints_rad=actual)
        deadline = follow_legs(robot, result, check, record, deadline, state)
        state["phase"] = "hold"
        goal = result["legs"][-1]["goal"]
        check()
        ack = robot.hold_settled(goal, deadline)
        state["phase"] = "observe"
        if not direct.observe_after_hold(robot, goal, deadline, record):
            raise RuntimeError(f"{result['legs'][-1]['name']} 유지 확인 실패")
        if result["legs"][-1]["name"] == "HOME":
            near(robot.read(timeout=0.), goal, HOME_TOL, "HOME 유지")
        if result.get("teach_stop"):
            measured = robot.read(timeout=0.)
            stage = result["legs"][-1]["name"]
            near(measured, goal, SETTLE_TOLERANCE, stage+" 유지")
            check()
            robot.finish_settled_hold()
            record("teach_stopped", stage=stage, hold=ack, joints_rad=measured, feedback_stamp_ns=robot.feedback_stamp())
            print(f"{stage} 자세 기록 완료. 실측 집게 {measured[-1]:.4f} rad. 토크 유지 중. 자동 복귀 없음. 손을 넣지 마세요.")
            return
        robot.finish_settled_hold()
        record("cycle_completed", hold=ack)
        print("HOME 복귀 및 정착 확인. 토크는 유지됩니다.")
    except BaseException as exc:
        remaining = (state.get("hover_wait_s", 0.) if state["phase"] not in ("hold", "observe") else 0.) + deadline-time.monotonic()
        # Request a stationary hold first. Never start a return in cleanup.
        try:
            robot.stop()
        except Exception as stop_error:
            state["stop_error"] = str(stop_error) or type(stop_error).__name__
            print(f"정지 요청 오류. 현장 확인 필요 ({state['stop_error']})", file=sys.stderr)
        command = state["command_rad"]
        error = None if command is None else command[ELBOW]-state["joints_rad"][ELBOW]
        log_abort(record, "cycle_interrupted", exc, **state, elbow_error_rad=error,
                  remaining_s=remaining)
        raise
    else:
        robot.stop()


def display(plan):
    if "ready" in plan:
        print("READY 실측 중앙값 rad", plan["ready"])
        print("열린 집게 준비 위치 mm (모델)", plan["ready_grasp_mm"],
              f"판 여유 {plan['ready_floor_mm']:.2f} mm")
    if "legs" not in plan:
        print("준비 자세 단독 검사. 왕복에는 HOME ZIP 필요.")
        return
    print("출발 실측 rad", plan["start"], "고정 HOME rad", plan["home"])
    print(f"경로 속도 상한 {PATH_SPEED:.0%} | 드라이버 baseline | 팔꿈치 추종 자동 감속 유지")
    if plan["legs"][0]["name"] == "READY":
        print(f"READY 이동 중 집게 자동 벌림 {plan['start'][-1]:.6f} → {plan['legs'][0]['goal'][-1]:g} rad. "
              "열림 정착 확인 후 HOVER로 이동합니다.")
    for leg in plan["legs"]:
        print(leg["name"], [round(v, 6) for v in leg["goal"]])
    s = plan["summary"]
    mode = "기하 및 동역학" if s["physics"] else "기하"
    print(f"기본 이동 {s['duration_s']:.2f} s | {mode} 검사 최소 여유 판 {s['floor_mm']:.2f} mm, "
          f"큐브 {s['cube_mm']:.2f} mm")
    if s["physics"]:
        print(f"모의 HOME 팔꿈치 추가 상승 {s['home_excess_rad']:.6f} rad")
        if "ready" in plan:
            print(f"모의 접근 팔꿈치 출발각 대비 상승 {s['rise_rad']:.6f} rad")
    if plan.get("teach_stop") and plan["legs"][-1]["name"] == "HOVER":
        print("큐브 상공 HOVER 정지 | 하강·닫기·자동 복귀 없음")
    elif plan.get("teach_stop"):
        print("교시용 빈 작업판 전용 | HOVER에서 약 25 mm 하강 후 LOWER 정지 | 자동 닫기·복귀 없음")
    else:
        print(f"HOME 팔꿈치 기본 보상 {-HOME_BIAS:.6f} rad | 처짐 보정 최대 {HOME_EXTRA_TICKS}틱")
    if "pad_mm" in plan:
        print(f"HOVER 정착 중 팔꿈치 미세 보정 최대 {HOVER_EXTRA_TICKS}틱 | 정착 기준 {SETTLE_TOLERANCE:g} rad")
        print("고정 패드 기준 mm", ruler.pair(plan["pad_mm"]))
    print(f"fix6 자동 감속 {SLOW_FROM:.3f} rad부터 | 전송 한계 {HOLD_AT:.3f} rad | "
          f"정체 한계 {STALL_S:g} s | 측정 대기 제외 {motion_limit_s(plan):g} s 이내")


def live(args, record):
    fingerprints, hashes, expected, _ = ruler.preflight(record)
    for path in ([args.home_zip] if args.to_home else [args.home_zip, args.ready_zip]):
        if not path.is_file():
            raise ValueError(f"정지 기록 ZIP을 확인하세요 {path}")
        fingerprints[path] = ruler.signature(path)
    os.environ["JETSON_CUBE_DRIVER_CONFIG"] = str(CONFIG/"driver.joints.yaml")
    with RobotIO(CONFIG/"robot.v1.json", enable_motion=args.execute) as robot:
        profile = direct.verify_driver(robot, hashes, expected, record)
        if profile.get("fix4_settled_hold") is not True:
            raise ValueError("정착 유지 지원 드라이버 필요")
        robot.prepare_settled_hold()
        gid = ruler.endpoint(robot)
        if ruler.measure_feedback(robot, 2.)["maximum_interval_s"] > robot.max_age:
            raise RuntimeError("관절 피드백 간격 초과")

        def check():
            if ruler.endpoint(robot) != gid:
                raise RuntimeError("드라이버 교체 감지")
            for path, original in fingerprints.items():
                if ruler.signature(path) != original:
                    raise RuntimeError(f"계획 후 변경된 파일 {path.name}")

        actual = ruler.session.fresh_start(robot, time.monotonic()+1.)
        record("cycle_start", joints_rad=actual, feedback_stamp_ns=robot.feedback_stamp(), motor_output=False)
        direct.validate_measured_start(actual, robot)
        check()
        worker = [os.environ["POLICY_PYTHON"], "-B", str(Path(__file__).resolve()), "--worker",
                  "--home-zip", str(args.home_zip),
                  "--point", *map(str, args.point), "--offset", *map(str, args.offset)]
        worker.extend(["--to-home"] if args.to_home else ["--ready-zip", str(args.ready_zip)])
        if args.teach_stop:
            worker.append("--teach-stop")
        if args.teach_hover:
            worker.append("--teach-hover")
        if args.simulate:
            worker.append("--simulate")
        output = subprocess.run(worker, input=json.dumps(actual), text=True, capture_output=True, timeout=180)
        if output.returncode:
            raise RuntimeError(output.stderr.strip().removeprefix("왕복 중단: ") or "왕복 경로 계산 실패")
        result = json.loads(output.stdout)
        check()
        validate(result, actual, robot, profile, to_home=args.to_home, physics=args.simulate,
                 teach_stop=args.teach_stop, teach_hover=args.teach_hover)
        display(result)
        if not args.execute:
            record("live_check", motor_output=False, joints_rad=actual, plan=result)
            print("장비 설정 및 무구동 검사 완료. 모터 출력 없음.")
            return
        record("cycle_plan", point=args.point, offset=args.offset, plan=result, to_home=args.to_home)
        token = "HOME" if args.to_home else "CYCLE"
        if args.teach_hover:
            token = "EMPTY HOVER"
            print("교시 기준점 mm", args.point, "보정 mm", args.offset)
            print("빈 집게로 큐브 상공까지 이동하여 정지합니다. 하강·닫기·자동 복귀 없음. 토크 유지.")
        elif args.teach_stop:
            token = "EMPTY LOWER"
            print("교시 기준점 mm", args.point, "보정 mm", args.offset)
            print("큐브와 장애물을 모두 치우세요. HOVER에서 대기하지 않고 LOWER까지 이동합니다.")
            print("LOWER에서 토크 유지 후 종료합니다. 자동 토크 해제와 HOME 복귀는 없습니다.")
        elif args.to_home:
            print(f"고정 HOME으로 이동하며 집게를 {actual[-1]:.6f} → {result['legs'][0]['goal'][-1]:g} rad로 엽니다.")
        else:
            print("고정점 mm", args.point, "보정 mm", args.offset, "HOVER 정착 후 Enter까지 대기.")
        if actual[-1] < result["legs"][0]["goal"][-1] - SETTLE_TOLERANCE:
            if not result.get("teach_stop"):
                token = "EMPTY " + token
            print("자동 벌림. 집게가 비어 있고 벌어질 공간이 충분한 경우에만 승인하세요.")
        if args.frames:
            import grasp_teach
            frame_dir = Path(record.stream.name).with_suffix(".frames")
            frame_dir.mkdir()
            if args.teach_hover:
                print("구동 전 큐브 기준 프레임 기록 중. 자동 위치 보정에 사용하지 않습니다.")
                grasp_teach.capture_frame(robot, gid, frame_dir, "mark", actual)
        if ruler.session.prompt(f"작업 영역·배선·정지 수단 확인 후 {token} 입력, Enter 취소 > ") != token:
            record("cancelled", motor_output=False)
            return
        follow(robot, result, check, record)
        if args.frames:
            stage = result["legs"][-1]["name"].lower()
            grasp_teach.capture_frame(robot, gid, frame_dir, stage, record.last_joints)
            print("토크 유지 중. 교시 정지 프레임 기록 단계 종료. 전 축 지지 및 구동 차단 절차 필요.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--ready-zip", type=Path)
    parser.add_argument("--home-zip", type=Path)
    parser.add_argument("--to-home", action="store_true", help="실측 출발 자세에서 HOME 단독 이동")
    teaching = parser.add_mutually_exclusive_group()
    teaching.add_argument("--teach-stop", action="store_true", help="빈 작업판에서 READY → HOVER → LOWER 후 정지")
    teaching.add_argument("--teach-hover", action="store_true", help="큐브 상공에서 정지·기록. 자동 복귀 없음")
    parser.add_argument("--frames", action="store_true", help="교시 중 이동 구간 밖에서 정지 프레임 저장")
    parser.add_argument("--simulate", action="store_true", help="무구동 검사에만 동역학 재생 추가")
    parser.add_argument("--point", nargs=2, type=float, default=[280., 0.])
    parser.add_argument("--offset", nargs=2, type=float, help="절대 보정 mm. 교시 기본 +10 0, 그 외 0 0")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-live", action="store_true", help="Verify installation and feedback without arming")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    teach_mode = args.teach_stop or args.teach_hover
    if args.frames and not (teach_mode and args.execute):
        parser.error("--frames는 --teach-hover 또는 --teach-stop의 --execute와 함께 사용하세요")
    if args.offset is None:
        args.offset = list(TEACH_OFFSET_MM) if teach_mode else [0., 0.]
    if teach_mode and (args.to_home or args.simulate or not args.home_zip or args.point != [280., 0.]):
        parser.error("교시 정지는 HOME·READY 기록과 고정점 (280, 0) 전용입니다. --simulate 사용 불가")
    if args.execute and args.simulate:
        parser.error("--simulate는 모터 출력 없는 검사 전용입니다. --execute와 함께 사용할 수 없습니다.")
    live_mode = args.worker or args.execute or args.check_live
    if args.to_home:
        if not live_mode or not args.home_zip or args.ready_zip or any(args.offset):
            parser.error("--to-home은 --home-zip과 --check-live 또는 --execute만 사용하세요")
    elif not args.ready_zip or ((live_mode or args.simulate) and not args.home_zip):
        parser.error("왕복에는 --ready-zip 및 --home-zip 필요")
    if args.worker:
        print(json.dumps(from_captures(args, json.loads(sys.stdin.read())), allow_nan=False))
        return
    label = "교시 정지" if teach_mode else "HOME 단독" if args.to_home else "왕복"
    print("기하 검사 + 동역학 재생 (무구동)" if args.simulate else "기하 검사 | 동역학 재생 안 함")
    print(f"{label} 최소 여유 | 작업판 {FLOOR_THRESHOLD_MM:.2f} mm 이상 | 큐브 {CUBE_THRESHOLD_MM:.2f} mm 이상",
          flush=True)
    if not args.execute and not args.check_live:
        result = from_captures(args)
        display(result)
        if "legs" in result and result["summary"]["duration_s"] + 2 >= motion_limit_s(result):
            raise ValueError("왕복 시간 한계 초과")
        print("무구동 검사 완료. 모터 출력 없음.")
        return
    if not os.environ.get("POLICY_PYTHON") or (args.execute and not sys.stdin.isatty()):
        parser.error("실행은 driver-python 및 대화형 터미널 필요")
    import fcntl
    logs = ROOT/"logs"
    logs.mkdir(exist_ok=True)
    with (logs/".trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=logs, prefix="pose_cycle_",
                                         suffix=".jsonl", delete=False) as stream:
            print("로그", stream.name)
            record = ruler.TrialJournal(stream)
            try:
                live(args, record)
            except BaseException as exc:
                log_abort(record, "aborted", exc)
                raise
            finally:
                print("세션 종료. 실제 정지와 토크 상태를 현장에서 확인하세요.")


if __name__ == "__main__":
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, interrupt)
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit(130)
    except Exception as exc:
        sys.exit(f"왕복 중단: {exc}")
