"""Plan a lift, transfer and vertical placement with a fixed jaw angle."""

import itertools
import math

import p2_alignment as align
from pose_cycle import BIAS, ELBOW, PATH_SPEED, PERIOD, TICK
from robot_io import _numbers

DWELL = 16
LIFT_M = .045
LIFT_SPEED = .30
PLACE_SPEED = .20
SETDOWN_ENTRY_M = .00075
IK_ERROR_M = .003


def board_target_mm(destination_mm):
    """Convert a board destination to model millimetres without pickup offsets."""
    # The P2 transform is rigid. Its pickup-only workspace restriction covers
    # the source cube. The transport endpoint is checked by IK and path screening.
    x, y = _numbers(list(destination_mm), 2, "destination board XY mm")
    dx = x - align.PIVOT_MM[0] - align.SHIFT_MM[0]
    dy = y - align.PIVOT_MM[1] - align.SHIFT_MM[1]
    return [align.PIVOT_MM[0] + align.COS*dx + align.SIN*dy,
            align.PIVOT_MM[1] - align.SIN*dx + align.COS*dy]


def _target(destination_mm):
    import numpy as np
    if destination_mm is None:
        # Older sessions stored only the policy's fixed model-space target.
        from advanced_pick_place.success import TARGET_XY
        return TARGET_XY.copy()
    return np.asarray(board_target_mm(destination_mm)) / 1000


def _grasp_frame(ik, q):
    import numpy as np

    xyz, normal, distal = ik.forward(q[:5])
    up = -distal
    return xyz, np.column_stack((normal, np.cross(up, normal), up))


def _payload(ik, q, attachment):
    xyz, rotation = _grasp_frame(ik, q)
    return xyz + rotation @ attachment


def _waypoints(engine, ik, stage, start, source, target, attachment, roll):
    import numpy as np
    from direct_transfer import placement_ik

    rows = [start.copy()]
    steps = max(2, math.ceil(float(np.linalg.norm(target-source))/.005))
    precision = .00035 if stage == "PLACE" else .001
    max_error = .001 if stage == "PLACE" else IK_ERROR_M
    for xyz in np.linspace(source, target, steps + 1)[1:]:
        q = rows[-1].copy()
        for _ in range(4):
            _, rotation = _grasp_frame(ik, q)
            q[:5] = placement_ik(ik, q, xyz-rotation @ attachment, engine.low,
                                   engine.high, roll=roll, pitch_weight=.05)
            if np.linalg.norm(_payload(ik, q, attachment)-xyz) <= precision:
                break
        if (np.linalg.norm(_payload(ik, q, attachment)-xyz) > max_error
                or abs(q[4]-roll) >= math.pi/2
                or max(abs(q-rows[-1])) > .18
                or np.any(q < engine.low) or np.any(q > engine.high)):
            raise ValueError(f"{stage}: 집힌 큐브의 운반 경로 IK 또는 손목 방향 불일치")
        rows.append(q)
    return np.asarray(rows)


def _leg(engine, stage, waypoints, start_command, fraction, *, end_bias=BIAS, shoulder_reserve=0.):
    import numpy as np

    count = len(waypoints)
    caps = min(PATH_SPEED, fraction)*engine.speeds
    caps[1] -= shoulder_reserve
    if caps[1] <= 0.:
        raise ValueError("어깨 보정 해제 속도 여유 부족")
    commands = waypoints.copy()
    correction = np.zeros(6)
    correction[ELBOW] = -end_bias
    if stage == "LIFT":
        u = np.linspace(0., 1., count)
        # Preserve the prior command at the start. Introduce the transport
        # elbow bias after the first quarter of the vertical lift.
        commands += (1-u)[:, None]*(start_command-waypoints[0])
        commands += np.maximum(0., (u-.25)/.75)[:, None]*correction
    else:
        commands += np.linspace(start_command-waypoints[0], correction, count)
    commands[:, 5] = start_command[5]
    # Allocate time to each spatial interval according to its limiting joint
    # and apply the baseline trapezoidal ramp along the whole path.
    intervals = np.maximum(np.max(np.abs(np.diff(commands, axis=0))/caps, axis=1), 1e-6)
    total = float(intervals.sum())
    knot = np.r_[0., np.cumsum(intervals)]/total
    knot[-1] = 1.
    ramp = .50
    ticks = math.ceil((max(ramp, total)+ramp)/PERIOD)
    while ticks*PERIOD < 22.:
        t = np.arange(ticks+1)*PERIOD
        duration = ticks*PERIOD
        u = np.where(t < ramp, t*t/(2*ramp), t-ramp/2)
        u = np.where(t > duration-ramp, duration-ramp-(duration-t)**2/(2*ramp), u)
        rows = np.column_stack([np.interp(u/(duration-ramp), knot, q) for q in commands.T])
        if (np.any(rows < engine.low) or np.any(rows > engine.high)):
            raise ValueError(f"{stage}: 팔꿈치 보상 경로가 관절 한계를 벗어남")
        if np.all(np.abs(np.diff(rows, axis=0)) <= caps*PERIOD + 1e-9):
            commands = np.vstack((rows[1:], np.repeat(rows[-1:], DWELL, axis=0)))
            return dict(name=stage, goal=waypoints[-1].tolist(), commands=commands.tolist(),
                        start_command=start_command.tolist())
        ticks += 1
    raise ValueError(f"{stage}: 제한 속도로 운반할 수 없음")


def _start(engine, start, start_command):
    import numpy as np

    q = np.asarray(_numbers(list(start), 6, "carry start"))
    command = q.copy() if start_command is None else np.asarray(
        _numbers(list(start_command), 6, "carry start command"))
    if (np.any(q < engine.low) or np.any(q > engine.high)
            or np.any(command < engine.low) or np.any(command > engine.high)
            or np.any(abs(command-q) > engine.steps)):
        raise ValueError("운반 출발각 또는 유지 명령이 관절·추종 한계를 벗어남")
    return q, command


def _height(height_error_mm):
    error, = _numbers([height_error_mm], 1, "table height error mm")
    if not 0. <= error <= 25.:
        raise ValueError("작업판 높이 오차는 0~25 mm 범위 필요")
    return error


def plan(engine, start, cube, destination_mm=None, *, height_error_mm=0., start_command=None,
         field_grip=None):
    """Return a geometry-only plan from a measured, independently verified grasp."""
    import numpy as np
    from advanced_pick_place.ee_policy import PoseKinematics

    q, command = _start(engine, start, start_command)
    cube = _numbers(list(cube), 3, "model cube pose")
    height_error_mm = _height(height_error_mm)
    env = engine.runner.env
    ik = PoseKinematics(env)
    center = np.array([cube[0], cube[1], env.surface_z + env.cube_half_size + height_error_mm/1000.])
    hand, rotation = _grasp_frame(ik, q)
    attachment = rotation.T @ (center-hand)
    cos_yaw, sin_yaw = math.cos(cube[2]), math.sin(cube[2])
    cube_rotation = np.array([[cos_yaw, -sin_yaw, 0.], [sin_yaw, cos_yaw, 0.], [0., 0., 1.]])
    attachment_rotation = rotation.T @ cube_rotation
    if np.linalg.norm(attachment) > .025:
        raise ValueError("운반 출발 집게와 큐브 기준 위치가 25 mm 이상 떨어짐")
    target_xy = _target(destination_mm)
    lifted = center + [0., 0., LIFT_M]
    target = np.r_[target_xy, lifted[2]]
    # With a confirmed field grip, the loaded jaw rests against the cube.
    # Keep its measured angle in the pose goals. _leg preserves the original
    # motor setpoint for every command, including the transition to CARRY.
    if field_grip is None:
        q[5] = command[5]
    lift = _waypoints(engine, ik, "LIFT", q, center, lifted, attachment, q[4])
    carry = _waypoints(engine, ik, "CARRY", lift[-1], lifted, target, attachment, q[4])
    lift_leg = _leg(engine, "LIFT", lift, command, LIFT_SPEED)
    # Run out the LIFT bias before ending above the target, so removing it
    # while descending cannot introduce a lateral displacement at setdown.
    reserve = 0.
    if field_grip is not None:
        from pick_motion import TRIM_TICKS, UNWIND_ROWS
        reserve = TRIM_TICKS*TICK/(UNWIND_ROWS*PERIOD)
    carry_leg = _leg(engine, "CARRY", carry, np.asarray(lift_leg["commands"][-1]),
                     PATH_SPEED, end_bias=0., shoulder_reserve=reserve)
    legs = [lift_leg, carry_leg]
    return dict(legs=legs, destination_mm=align.model_to_board_xy(*(1000*target_xy)),
                destination_model_mm=(1000*target_xy).tolist(), lift_mm=1000*LIFT_M,
                duration_s=PERIOD*sum(len(leg["commands"]) for leg in legs),
                attachment=attachment.tolist(), attachment_rotation=attachment_rotation.tolist(),
                held_data=dict(cube=list(cube), center=attachment.tolist(),
                               rotation=attachment_rotation.tolist()),
                height_error_mm=height_error_mm)


def _bottom_model(engine, attachment, attachment_rotation):
    import numpy as np
    from advanced_pick_place.ee_policy import PoseKinematics

    offset = np.asarray(_numbers(list(attachment), 3, "cube local center"))
    local_rotation = np.asarray(attachment_rotation, dtype=float)
    if (local_rotation.shape != (3, 3) or not np.isfinite(local_rotation).all()
            or not np.allclose(local_rotation.T @ local_rotation, np.eye(3), atol=1e-6)
            or not math.isclose(float(np.linalg.det(local_rotation)), 1., abs_tol=1e-6)):
        raise ValueError("놓기 경로에는 인양 전 확인한 큐브 방향 기록이 필요합니다")
    env = engine.runner.env
    ik = PoseKinematics(env)

    def lowest(candidate):
        hand, frame = _grasp_frame(ik, candidate)
        rotation = frame @ local_rotation
        center = hand + frame @ offset
        return float(center[2]-env.cube_half_size*np.abs(rotation[2]).sum())

    return ik, offset, lowest


def bottom_mm(engine, start, attachment, attachment_rotation):
    """Estimate the held cube's lowest corner above the uncorrected model board."""
    q, _ = _start(engine, start, None)
    _, _, lowest = _bottom_model(engine, attachment, attachment_rotation)
    return 1000*(lowest(q)-engine.runner.env.surface_z)


def resume_carry(engine, start, held_data, destination_model_mm, *, height_error_mm, start_command,
                 destination_mm=None):
    """Plan only the horizontal transfer from a fresh, already airborne hold."""
    import numpy as np
    from pick_motion import check_load

    if start_command is None or not held_data.get("field_grip"):
        raise ValueError("공중 운반에는 확인된 유지 명령과 실측 파지 기록이 필요합니다")
    q, command = _start(engine, start, start_command)
    if np.max(abs(q[:5]-command[:5])) > .005 or command[5] != q[5]:
        raise ValueError("공중 정지 자세와 현재 유지 명령 불일치")
    check_load(held_data["field_grip"], q[-1], command[-1])
    target_xy = _target(destination_mm)
    if not np.allclose(_numbers(list(destination_model_mm), 2, "destination model XY mm"),
                       1000*target_xy, rtol=0., atol=1e-6):
        raise ValueError("기존 운반 목적지와 모델 목표점 불일치")

    height_error_mm = _height(height_error_mm)
    board = engine.runner.env.surface_z + height_error_mm/1000.
    ik, offset, lowest = _bottom_model(engine, held_data["center"], held_data["rotation"])
    if np.linalg.norm(offset) > .025 or lowest(q)-board < .015:
        raise ValueError("공중 운반 출발 위치 또는 큐브 최하단 여유 부족")
    source = _payload(ik, q, offset)
    target = np.r_[target_xy, source[2]]
    points = _waypoints(engine, ik, "CARRY", q, source, target, offset, q[4])
    if min(lowest(points[-1]), lowest(np.rint(points[-1]/TICK)*TICK))-board < .015:
        raise ValueError("목표점에서 하강을 시작할 수 있는 큐브 높이 부족")
    leg = _leg(engine, "CARRY", points, command, PATH_SPEED, end_bias=0.)
    return dict(legs=[leg], destination_mm=align.model_to_board_xy(*(1000*target_xy)),
                destination_model_mm=(1000*target_xy).tolist(), lift_mm=0.,
                duration_s=PERIOD*len(leg["commands"]), held_data=held_data,
                field_grip=held_data["field_grip"], height_error_mm=height_error_mm,
                start_cube_gap_mm=1000*(lowest(q)-board))


def _surface_goal(engine, ik, offset, entry, lowest, board):
    """Finish on the nearest reachable encoder step above the measured board."""
    import numpy as np

    # Search only the vertical-plane joints. Do not change pan, roll or grip.
    xy = _payload(ik, entry, offset)[:2]
    base = np.rint(entry[1:4]/TICK)
    candidates = []
    for delta in itertools.product(range(-2, 3), repeat=3):
        q = entry.copy()
        q[1:4] = (base+delta)*TICK
        if np.any(q < engine.low) or np.any(q > engine.high):
            continue
        gap = lowest(q)-board
        rounded_gap = lowest(np.rint(q/TICK)*TICK)-board
        if not 0. <= min(gap, rounded_gap) <= max(gap, rounded_gap) <= .0002:
            continue
        shift = np.linalg.norm(_payload(ik, q, offset)[:2]-xy)
        if shift > .0005:
            continue
        candidates.append((max(gap, rounded_gap), shift, q))
    for _, _, q in sorted(candidates, key=lambda candidate: candidate[:2]):
        points = np.linspace(entry, q, 17)
        if all(lowest(p) >= board for p in np.rint(points/TICK)*TICK):
            return q
    raise ValueError("목표판을 침범하지 않고 바닥에 맞출 수 있는 엔코더 위치 없음")


def placement(engine, start, attachment, destination_model_mm, *, height_error_mm=0.,
              attachment_rotation=None, start_command=None, field_grip=None):
    """Lower from the verified airborne pose, with closure unchanged."""
    import numpy as np

    q, command = _start(engine, start, start_command)
    ik, offset, lowest = _bottom_model(engine, attachment, attachment_rotation)
    destination = np.asarray(_numbers(list(destination_model_mm), 2, "destination model XY mm"))/1000
    board = engine.runner.env.surface_z + _height(height_error_mm)/1000

    source = _payload(ik, q, offset)
    if np.linalg.norm(source[:2]-destination) > .003 or lowest(q)-board < .015:
        raise ValueError("놓기 전 공중 도착 위치 또는 큐브 높이 확인 실패")
    gap = SETDOWN_ENTRY_M
    target = source.copy()
    target[2] -= lowest(q)-board-gap
    if field_grip is None:
        q[5] = command[5]
    for _ in range(5):
        rows = _waypoints(engine, ik, "PLACE", q, source, target, offset, q[4])
        final_gap = lowest(rows[-1])-board
        quantized_gap = lowest(np.rint(rows[-1]/TICK)*TICK)-board
        if .0005 <= final_gap <= .001 and 0. <= quantized_gap <= .001:
            end = _surface_goal(engine, ik, offset, rows[-1], lowest, board)
            rows = np.vstack((rows, end))
            final_gap = lowest(end)-board
            quantized_gap = lowest(np.rint(end/TICK)*TICK)-board
            leg = _leg(engine, "PLACE", rows, command, PLACE_SPEED, end_bias=0.)
            return dict(legs=[leg], duration_s=PERIOD*len(leg["commands"]),
                        setdown_gap_mm=1000*final_gap, setdown_quantized_gap_mm=1000*quantized_gap,
                        destination_model_mm=(1000*destination).tolist())
        correction = gap-final_gap
        if quantized_gap > .001:
            correction = min(correction, .00085-quantized_gap)
        elif quantized_gap < 0.:
            correction = max(correction, .00015-quantized_gap)
        target[2] += correction
    raise ValueError("놓기 끝점의 큐브 바닥 간격 0.5~1 mm 확보 실패")
