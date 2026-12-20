"""Plan an open-jaw approach to a camera-detected cube on the calibrated board."""
import json
import math
from functools import lru_cache
from pathlib import Path

import p2_alignment as alignment
import ruler
from robot_io import _numbers


BOARD_X_MIN = .270
BOARD_X_MAX = .330
BOARD_Y_ABS_MAX = .060
SQUARE_YAW_PERIOD = math.pi / 2
TILTED_PAD_ALLOWANCE_M = .0035


@lru_cache(maxsize=2)
def _reference(path, archive_signature, config_signature):
    # Only the stationary ZIPs are invariant for one policy process. Do not
    # cache perceived cubes, live joints, IK paths or collision decisions.
    from make_route import captured_joints
    mapping = json.loads((ruler.CONFIG / "robot.v1.json").read_bytes())
    q, capture_id = captured_joints(path, mapping)
    return tuple(q), capture_id


def reference(path):
    path = Path(path)
    q, capture_id = _reference(path, ruler.signature(path), ruler.signature(ruler.CONFIG / "robot.v1.json"))
    return list(q), capture_id


def targets(board_pose, offset_mm):
    """Apply the board transform to the obstacle, then shift only the approach."""
    x, y, yaw = _numbers(board_pose, 3, "detected board pose")
    if not (BOARD_X_MIN-1e-9 <= x <= BOARD_X_MAX+1e-9 and abs(y) <= BOARD_Y_ABS_MAX+1e-9):
        raise ValueError("큐브 중심이 작업판 X 270~330 mm, Y ±60 mm 범위 밖입니다")
    yaw = math.remainder(yaw, SQUARE_YAW_PERIOD)
    dx = x*1000 - alignment.PIVOT_MM[0] - alignment.SHIFT_MM[0]
    dy = y*1000 - alignment.PIVOT_MM[1] - alignment.SHIFT_MM[1]
    cube = [
        (alignment.PIVOT_MM[0] + alignment.COS*dx + alignment.SIN*dy)/1000,
        (alignment.PIVOT_MM[1] - alignment.SIN*dx + alignment.COS*dy)/1000,
        math.remainder(yaw-alignment.ANGLE_RAD, SQUARE_YAW_PERIOD),
    ]
    dx, dy = _numbers(offset_mm, 2, "pickup offset mm")
    if math.hypot(dx, dy) > ruler.MAX_OFFSET_MM + 1e-9:
        raise ValueError(f"XY 보정 합계의 허용 범위는 {ruler.MAX_OFFSET_MM:g} mm입니다")
    target = [
        cube[0] + (alignment.COS * dx + alignment.SIN * dy) / 1000,
        cube[1] + (-alignment.SIN * dx + alignment.COS * dy) / 1000,
    ]
    return cube, target


def _approach_targets(engine, ready, cube, target):
    """Use the measured square heading and search both pairs of cube faces."""
    import numpy as np
    from advanced_pick_place.ee_policy import PoseKinematics

    runner = engine.runner
    actor = runner.actor
    actor.kinematics = PoseKinematics(runner.env)
    observation = np.zeros_like(runner.observation)
    # Only a static landmark is needed, so the training episode's sampling
    # rectangle need not contain the calibrated obstacle in model coordinates.
    observation[1:3] = cube[:2]
    observation[3:5] = [math.sin(4*cube[2]), math.cos(4*cube[2])]
    fitted = actor.targets_for(observation)
    reference_normal = fitted[1, 3:5]
    if np.linalg.norm(reference_normal) < 1e-6:
        raise ValueError("파지 기준 패드 방향을 확인할 수 없습니다")
    reference_yaw = math.atan2(*reference_normal[::-1])
    primary_yaw = reference_yaw + math.remainder(cube[2] - reference_yaw, SQUARE_YAW_PERIOD)
    candidates = []
    for face_yaw in (primary_yaw, primary_yaw + SQUARE_YAW_PERIOD):
        actor.targets = _aligned_landmarks(fitted, cube, face_yaw)
        for label, wide in _hover_candidates(engine, ready, actor, target, cube):
            candidates.append((label, wide, actor.targets))
    if not candidates:
        raise ValueError("큐브 방향과 관절 한계를 만족하는 접근 IK 해 없음")
    candidates.sort(key=lambda item: (abs(item[1][4]-ready[4]), np.linalg.norm(item[1]-ready)))
    for label, wide, landmarks in candidates:
        actor.targets = landmarks
        yield label, wide


def _aligned_landmarks(fitted, cube, face_yaw):
    """Align the pad axis to a cube face while retaining the approach pitch."""
    import numpy as np

    landmarks = fitted.copy()
    face = np.array([math.cos(face_yaw), math.sin(face_yaw)])
    for row in landmarks[:2]:
        normal, distal = row[3:6], row[6:9]
        if abs(distal[2]) < 1e-6 or np.linalg.norm(normal[:2]) < 1e-6:
            raise ValueError("큐브 면에 맞출 수 없는 패드 또는 접근 방향")
        angle = face_yaw - math.atan2(*normal[:2][::-1])
        c, s = math.cos(angle), math.sin(angle)
        row[:2] = cube[:2] + np.array([[c, -s], [s, c]]) @ (row[:2] - cube[:2])
        # Keep the jaw and approach directions orthogonal. Rotating only the
        # horizontal jaw component cannot preserve the original jaw tilt.
        normal[:] = [*face, -(face @ distal[:2]) / distal[2]]
        normal /= np.linalg.norm(normal)
    return landmarks


def _hover_candidates(engine, ready, actor, target, cube):
    import numpy as np
    from direct_plan import EXTRA_HEIGHT_M
    from pick_path import _solve

    ik = actor.kinematics
    base = actor.targets[0, :9].astype(float, copy=True)
    base[:2] += target - cube[:2]
    base[2] += EXTRA_HEIGHT_M
    template = np.array([math.atan2(target[1], target[0]), -.55, .85, .6, 1.5])
    candidates = []
    for label, sign in (("original", 1.), ("reversed", -1.)):
        desired = base.copy()
        desired[3:6] *= sign
        for seed in (ready[:5], template, template*[1., 1., 1., 1., -1.]):
            try:
                q = _solve(ik, desired, seed, engine.low, engine.high)
                xyz, normal, distal = ik.forward(q)
                if (np.any((q < engine.low[:5]+.03) | (q > engine.high[:5]-.03))
                        or np.linalg.norm(xyz[:2]-target) > .005
                        or np.linalg.norm(normal-desired[3:6]) > .10
                        or np.linalg.norm(distal-desired[6:9]) > .10):
                    continue
                wide = np.r_[q, ready[-1]]
                ruler.posture(wide.tolist(), engine.low, engine.high)
            except ValueError:
                continue
            if not any(np.max(abs(wide-other)) < 1e-5 for _, other in candidates):
                candidates.append((label, wide))
    return sorted(candidates, key=lambda pair: (abs(pair[1][4]-ready[4]), np.linalg.norm(pair[1]-ready)))


def _sample_descent(ik, start, goal, low, high):
    """Turn the wrist while descending, finishing the turn before the last 22%."""
    import numpy as np
    import pick_path

    first, last = (ik.forward(q[:5])[0] for q in (start, goal))
    if first[2] <= last[2]+.010:
        raise ValueError("READY가 연속 하강에 필요한 높이를 확보하지 못했습니다")
    samples = [start]
    for u in np.linspace(0., 1., 41)[1:-1]:
        part = min(u/.78, 1.)
        mix = part*part*(3.-2.*part)
        xyz = np.r_[first[:2]+mix*(last[:2]-first[:2]), first[2]+u*(last[2]-first[2])]
        # Blending the two tool axes separately can request a sixth degree
        # of freedom mid-turn. Use a reachable frame, then solve for XYZ.
        _, normal, distal = ik.forward(start[:5] + mix*(goal[:5]-start[:5]))
        q = pick_path._solve(ik, np.r_[xyz, normal, distal], samples[-1][:5], low, high)
        samples.append(np.r_[q, goal[-1]])
    return np.vstack((*samples, goal))


def _open_goal(engine, scene, cube, target, orientation, hover, z_mm):
    """Keep the calibrated target and the observed cube between the open pads."""
    import pick_path
    import pose_cycle as cycle

    env, actor = engine.runner.env, engine.runner.actor
    axis = pick_path._unit(actor.targets[1, 3:5])
    if orientation == "reversed":
        axis = -axis
    # The board X offset can now point through the fixed pad into the cube.
    # Preserve the tangential correction and allow space for the inclined pad.
    inward = float((target - cube[:2]) @ axis)
    setbacks = [max(inward, 0.) + TILTED_PAD_ALLOWANCE_M]
    if inward < pick_path.FIXED_PAD_OUTSET_M:
        setbacks.insert(0, 0.)
    for setback in setbacks:
        try:
            focus = target - setback * axis
            goal, face = pick_path._pregrasp(engine, cube, focus, orientation, hover, z_mm)
            pads = pick_path._pads(env, scene.data, goal)
            spread = (pads[:, :2] - target) @ face
            for span in (spread, (pads[:, :2] - cube[:2]) @ face):
                if span[0] >= -env.cube_half_size or span[1] <= env.cube_half_size:
                    raise ValueError("열린 패드가 큐브 양면을 감싸지 못했습니다")
            end = goal.copy()
            end[cycle.ELBOW] -= cycle.BIAS
            for row in (goal, *cycle.hover_options(goal, end)):
                scene.measure(row, "PREGRASP")
            return goal, spread, setback
        except ValueError:
            if setback == setbacks[-1]:
                raise


def _approach(engine, start, origin, ready, cube, target, height, z_mm, screen, *, via_ready):
    """Use the same wrist alignment for HOME → READY and repeated NEXT approaches."""
    import numpy as np
    import pick_path
    import pose_cycle as cycle
    import random_motion
    from pick_clearance import Scene

    prefix = []
    if via_ready:
        seed = np.asarray(ready)
        rows = cycle.segment(start, seed, engine.speeds, True, cycle.BIAS)
        prefix.append(dict(name="READY", goal=seed.tolist(),
                           commands=np.vstack((rows, np.tile(rows[-1], (cycle.dwell_ticks("READY"), 1)))).tolist()))
        hold = rows[-1]
    else:
        random_motion.check_ready_hold(start, origin, ready)
        if np.any(np.abs(start - origin) > engine.steps):
            raise ValueError("READY 실측과 유지 명령 편차가 추종 한계를 벗어났습니다")
        seed = np.r_[start[:5], origin[-1]]
        hold = origin
    env = engine.runner.env
    scene = Scene(engine, cube, height_error_mm=height, board_workspace=True)
    failures = []
    for orientation, hover in _approach_targets(engine, seed, cube, target):
        try:
            ik = engine.runner.actor.kinematics
            goal, spread, setback = _open_goal(engine, scene, cube, target, orientation, hover, height + z_mm)
            nominal = _sample_descent(ik, seed, goal, engine.low, engine.high)
            if np.max(np.abs(nominal[:, 4] - start[4])) >= math.pi / 2:
                raise ValueError("연속 접근 손목 회전 90도 이상")
            # Start at the exact previous hold and reach full elbow compensation
            # before entering the feedback-gated final descent.
            progress = np.minimum(1., np.linspace(0., 2., len(nominal)))[:, None]
            trim = np.zeros(6)
            trim[cycle.ELBOW] = -cycle.BIAS
            commands = nominal + (1. - progress) * (hold - seed) + progress * trim
            commands[0] = hold
            rows, slow_from = pick_path._time_path(commands, engine.speeds, engine.steps)
            xyz = ik.forward(goal[:5])[0]
            commands = np.vstack((rows, np.repeat(rows[-1:], pick_path.PREGRASP_DWELL, axis=0))).tolist()
            leg = dict(name="PREGRASP", goal=goal.tolist(), commands=commands)
            if not via_ready:
                leg["nominal_commands"] = nominal.tolist()
            legs = [*prefix, leg]
            result = dict(legs=legs, reference=goal.tolist(), orientation=orientation,
                          duration_s=sum(len(part["commands"]) for part in legs)*cycle.PERIOD,
                          grasp_mm=(xyz*1000).tolist(), pad_setback_mm=setback*1000,
                          z_above_board_mm=float((xyz[2]-env.surface_z)*1000),
                          z_adjust_mm=z_mm, height_error_mm=height, pad_span_mm=(spread*1000).tolist(),
                          path_speed=pick_path.APPROACH_SPEED, final_speed=pick_path.FINAL_SPEED,
                          slow_from=slow_from)
            screen(result)
            leg.pop("nominal_commands", None)
            return result
        except ValueError as exc:
            failures.append(f"{orientation}: {exc}")
    raise ValueError(" / ".join(failures) or "연속 접근 후보 없음")


def plan(engine, start, settings, board_pose, start_command=None):
    """Plan from HOME or an acknowledged READY hold for a board pose in m, m, rad."""
    import numpy as np
    import pick_path
    import pose_cycle
    import random_screen

    start = list(_numbers(start, 6, "measured start"))
    board_pose = list(_numbers(board_pose, 3, "detected board pose"))
    cube, target = targets(board_pose, settings["offset_mm"])

    height, z_mm = _numbers([settings["height_error_mm"], settings["z_mm"]], 2, "height correction mm")
    if abs(z_mm) > pick_path.MAX_Z_ADJUST_MM or not 0. <= height <= 25.:
        raise ValueError("작업판 높이 또는 Z 보정 범위 초과")
    ready, ready_id = reference(settings["ready_zip"])
    ready_cache = {}

    def screen(candidate):
        random_screen.align_pregrasp(engine, candidate, cube)
        candidate["screen"] = random_screen.screen(
            engine, start, candidate["legs"], cube, height_error_mm=height, start_command=start_command,
            slow_from=candidate["slow_from"], ready_cache=ready_cache)

    home = None
    if start_command is None:
        home, home_id = reference(settings["home_zip"])
        if home_id == ready_id:
            raise ValueError("별도 HOME 및 READY 기록이 필요합니다")
        # A low, previously interrupted pose is not a safe invitation to run HOME.
        pose_cycle.near(start[:5], home[:5], pose_cycle.HOME_TOL,
                        "기록된 HOME에서만 접근 가능. 자동 복귀 없음", names=pose_cycle.JOINTS[:5])
        pose_cycle.check_start(start, engine.low, engine.high, departure_home=home)
        origin = start
    else:
        origin = list(_numbers(start_command, 6, "READY hold command"))
        if not pose_cycle.APPROACH_OPEN <= origin[-1] <= pose_cycle.APPROACH_OPEN + pose_cycle.TICK:
            raise ValueError("READY의 열린 집게 유지 명령이 필요합니다")
    opening = pose_cycle.opening_goal(origin, False)
    ready = pose_cycle.reference(ready, engine.low, engine.high, "READY", opening)
    result = _approach(engine, np.asarray(start), np.asarray(origin), ready,
                       np.asarray(cube), np.asarray(target), height, z_mm, screen,
                       via_ready=start_command is None)

    result.update(start=start, origin=origin, home=home, ready=ready,
                  low=engine.low.tolist(), high=engine.high.tolist(),
                  board_pose=board_pose, cube_model_pose=cube, target_model_xy=target,
                  estimate_pregrasp=alignment.model_to_board_xy(*result["grasp_mm"][:2]))
    return result
