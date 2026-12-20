"""Plan an open-jaw retreat and a checked return to recorded READY or HOME."""
import math

import numpy as np

from elbow_correction import MAX_TRIM
import pick_carry
from pick_path import _solve
import pose_cycle as cycle
import random_path
import random_screen


SPEED_FRACTION = .20
RISES_MM = (45, 35, 55)
MAX_XY_DRIFT_M = .002
MAX_VERTICAL_BACKTRACK_M = .001
MAX_RETURN_S = 45.


def _dense(path):
    subdivisions = max(1, math.ceil(np.max(np.abs(np.diff(path, axis=0))) / .004))
    segments = np.linspace(path[:-1], path[1:], subdivisions, endpoint=False, axis=1)
    return np.vstack((segments.reshape(-1, 6), path[-1]))


def _vertical(ik, path, rise_mm):
    # FK between commands, including the rounded encoder grid trajectories.
    rounded = np.rint(path / cycle.TICK) * cycle.TICK
    for trace in (_dense(path), _dense(rounded)):
        source = ik.forward(trace[0, :5])[0]
        highest = source[2]
        for q in trace[1:]:
            xyz = ik.forward(q[:5])[0]
            if (np.linalg.norm(xyz[:2] - source[:2]) > MAX_XY_DRIFT_M
                    or xyz[2] < highest - MAX_VERTICAL_BACKTRACK_M):
                raise ValueError("RETREAT: 수직 경로 편차 또는 하강")
            highest = max(highest, xyz[2])
        if (xyz[2] - source[2]) * 1000 < rise_mm - 3.:
            raise ValueError("RETREAT: 목표 수직 상승 거리 미달")
    return float((ik.forward(path[-1, :5])[0][2] - ik.forward(path[0, :5])[0][2]) * 1000)


def _rise(engine, ik, source, rise_mm):
    xyz, normal, distal = ik.forward(source[:5])
    waypoints = [source]
    for height_mm in range(5, rise_mm + 1, 5):
        desired = np.r_[xyz + [0., 0., height_mm / 1000], normal, distal]
        arm = _solve(ik, desired, waypoints[-1][:5], engine.low, engine.high)
        if np.max(abs(arm - waypoints[-1][:5])) > .12:
            raise ValueError("RETREAT: 역기구학 관절 변위 초과")
        waypoints.append(np.r_[arm, source[-1]])
    return np.asarray(waypoints)


def _return_leg(engine, start, goal, *, name="BACK_READY", lead_handoff=False):
    # A long return may exceed the carry planner's per-leg time allowance
    # at twenty percent even after a compact vertical withdrawal.
    delta = goal - start
    caps = np.minimum(SPEED_FRACTION * engine.speeds, engine.steps / cycle.PERIOD)
    ramp = .50
    ticks = math.ceil((max(ramp, np.max(abs(delta) / caps)) + ramp) / cycle.PERIOD)
    duration = ticks * cycle.PERIOD
    if duration > MAX_RETURN_S:
        raise ValueError(f"{name}: 제한 시간에 복귀할 수 없습니다")
    t = np.arange(1, ticks + 1) * cycle.PERIOD
    progress = np.where(t < ramp, t**2 / (2*ramp), t - ramp/2)
    progress = np.where(t > duration - ramp, duration - ramp - (duration - t)**2 / (2*ramp), progress)
    rows = start + np.outer(progress / (duration - ramp), delta)
    rows[-1] = goal
    if lead_handoff:
        # Reserve one encoder tick per period while the controller tapers
        # any shoulder/elbow correction from the departure.
        anchors = np.vstack((start, rows[:3]))
        blend = np.stack(((anchors[:-1] + anchors[1:]) / 2., anchors[1:]), axis=1)
        rows = np.vstack((blend.reshape(-1, 6), rows[3:]))
    commands = np.vstack((rows, np.repeat(rows[-1:], pick_carry.DWELL, axis=0)))
    return dict(name=name, goal=goal.tolist(), commands=commands.tolist(), start_command=start.tolist())


def _return_departure(engine, origin, goal, rise_mm, name):
    from advanced_pick_place.ee_policy import PoseKinematics

    ik = PoseKinematics(engine.runner.env)
    waypoints = _rise(engine, ik, origin, rise_mm)
    deltas = np.diff(waypoints, axis=0)
    axes = [cycle.JOINTS.index("shoulder_lift"), cycle.ELBOW]
    if np.any(deltas[:, axes] >= 0.):
        raise ValueError(f"{name} 이탈 중 어깨/팔꿈치가 상승 방향과 일치하지 않습니다")
    step = np.minimum(SPEED_FRACTION * engine.speeds * cycle.PERIOD, engine.steps)
    step[axes] -= cycle.TICK
    if np.any(step <= 0.):
        raise ValueError(f"{name} 이탈 시 보정 속도 여유가 없습니다")
    count = np.ceil(np.max(np.abs(deltas) / step, axis=1)).astype(int)
    lead = np.vstack([np.linspace(a, b, n + 1)[1:] for a, b, n in zip(
        waypoints[:-1], waypoints[1:], count, strict=True)])
    lead_mm = _vertical(ik, np.vstack((origin, lead)), rise_mm)
    back = _return_leg(engine, lead[-1], goal, name=name, lead_handoff=True)
    back.update(commands=[*lead.tolist(), *back["commands"]], start_command=origin.tolist(),
                lead_rows=len(lead), lead_mm=lead_mm)
    return back


def _plan_return(engine, start, start_command, settings, board_pose, destination):
    """Return directly from the measured, open-jaw post-retreat pose."""
    if start_command is None:
        raise ValueError(f"{destination} 복귀에 정지 관절값 기준이 필요합니다")
    q, origin = pick_carry._start(engine, start, start_command)
    if (not .55 <= origin[-1] <= .55 + cycle.TICK + 1e-9
            or abs(q[-1] - origin[-1]) > .012
            or np.any(abs(q[:5] - origin[:5]) > .005)):
        raise ValueError(f"{destination} 복귀 실측과 열린 집게 기준이 일치하지 않습니다")
    cube, _ = random_path.targets(board_pose, settings["offset_mm"])
    key = destination.lower()
    name = "BACK_READY" if destination == "READY" else destination
    reference, _ = random_path.reference(settings[f"{key}_zip"])
    goal = np.asarray(cycle.reference(reference, engine.low, engine.high, destination, origin[-1]))
    height = settings["height_error_mm"]

    def checked(back):
        return random_screen.screen(engine, q.tolist(), [back], cube,
                                    height_error_mm=height, start_command=origin.tolist())

    scene = random_screen.Scene(engine, cube, height_error_mm=height, board_workspace=True)
    try:
        for point in (q, origin, np.rint(q / cycle.TICK) * cycle.TICK,
                      np.rint(origin / cycle.TICK) * cycle.TICK):
            scene.measure(point, "READY")
    except ValueError:
        for rise_mm in (5, 10):
            try:
                back = _return_departure(engine, origin, goal, rise_mm, name)
                end = np.asarray(back["commands"][back["lead_rows"] - 1])
                for endpoint in (end, np.rint(end / cycle.TICK) * cycle.TICK):
                    scene.measure(endpoint, "READY")
                screen = checked(back)
                break
            except ValueError as exc:
                departure_error = exc
        else:
            raise ValueError(f"{destination} 초기 상승 경로를 계산할 수 없습니다. {departure_error}") from departure_error
    else:
        back = _return_leg(engine, origin, goal, name=name)
        screen = checked(back)
    if screen.get("departure_rows"):
        back["departure_rows"] = screen["departure_rows"]
    return dict(start=q.tolist(), origin=origin.tolist(), legs=[back],
                low=engine.low.tolist(), high=engine.high.tolist(), screen=screen,
                rise_mm=0., duration_s=cycle.PERIOD * len(back["commands"]),
                **{key: list(reference)})


def plan_ready(engine, start, start_command, settings, board_pose):
    return _plan_return(engine, start, start_command, settings, board_pose, "READY")


def plan_home(engine, start, start_command, settings, board_pose):
    return _plan_return(engine, start, start_command, settings, board_pose, "HOME")


def plan(engine, start, start_command, settings, board_pose, *, to_home=False):
    """Calculate the return with the cube left at the last observed position."""
    from advanced_pick_place.ee_policy import PoseKinematics

    if start_command is None:
        raise ValueError("PREGRASP 유지 명령 기록이 필요합니다")
    q, origin = pick_carry._start(engine, start, start_command)
    measured_to_hold = abs(q - origin)
    tolerances = np.full(6, cycle.SETTLE_TOLERANCE)
    tolerances[cycle.ELBOW] += MAX_TRIM
    if (not .55 <= origin[-1] <= .55 + cycle.TICK + 1e-9
            or measured_to_hold[-1] > .012
            or np.any(measured_to_hold > tolerances)):
        raise ValueError("현재 관절과 열린 집게 유지 명령이 일치하지 않습니다")

    cube, _ = random_path.targets(board_pose, settings["offset_mm"])
    destination = "HOME" if to_home else "READY"
    key = destination.lower()
    name = "HOME" if to_home else "BACK_READY"
    reference, _ = random_path.reference(settings[f"{key}_zip"])
    goal = np.asarray(cycle.reference(reference, engine.low, engine.high, destination, origin[-1]))
    ik = PoseKinematics(engine.runner.env)
    errors = []
    for rise_mm in RISES_MM:
        try:
            # Screen both the measured pose and the exact retained hold.
            # Keep the offset through the vertical phase to avoid a sideways
            # correction while the cube is still between the open jaws.
            nominal = _rise(engine, ik, q, rise_mm)
            waypoints = _rise(engine, ik, origin, rise_mm)
            _vertical(ik, nominal, rise_mm)
            up = pick_carry._leg(engine, "RETREAT", waypoints, origin, SPEED_FRACTION, end_bias=0.)
            up["nominal_commands"] = nominal[1:].tolist()
            actual_rise = _vertical(ik, np.vstack((origin, up["commands"])), rise_mm)
            end = np.asarray(up["commands"][-1])
            back = _return_leg(engine, end, goal, name=name)
            back["nominal_commands"] = [nominal[-1].tolist(), goal.tolist()]
            legs = [up, back]
            duration = cycle.PERIOD * sum(len(leg["commands"]) for leg in legs)
            if duration + cycle.HANDOFF_S >= 60.:
                raise ValueError(f"RETREAT/{destination} 전체 복귀 시간이 초과됩니다")
            screen = random_screen.screen(engine, q.tolist(), legs, cube,
                                          height_error_mm=settings["height_error_mm"],
                                          start_command=origin.tolist())
            return dict(start=q.tolist(), origin=origin.tolist(), legs=legs,
                        low=engine.low.tolist(), high=engine.high.tolist(), screen=screen,
                        rise_mm=actual_rise, duration_s=duration, **{key: list(reference)})
        except ValueError as exc:
            errors.append(f"{rise_mm} mm: {exc}")
    raise ValueError("수직 후퇴 경로 확보 실패. " + " / ".join(errors))
