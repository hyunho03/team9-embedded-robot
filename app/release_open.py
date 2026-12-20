"""Plan gripper opening with the arm fixed and the cube supported."""

import math

import numpy as np

import pick_carry
import pick_clearance
import pick_motion
from direct_plan import MIN_BOARD_M, first_issue


SUPPORT_ALIGNMENT_MM = 2.


def plan(engine, start, held_data, *, height_error_mm, confirmed_supported):
    if confirmed_supported is not True:
        raise ValueError("큐브가 판에 안정적으로 지지되는지 먼저 확인하세요")
    q, _ = pick_carry._start(engine, start, None)
    height_error_mm = pick_carry._height(height_error_mm)
    supported_height_mm = pick_carry.bottom_mm(
        engine, q, held_data["center"], held_data["rotation"])
    pick_carry._height(supported_height_mm)
    if abs(supported_height_mm - height_error_mm) > SUPPORT_ALIGNMENT_MM:
        raise ValueError("실측 지지 확인과 기록상 큐브 높이 차이가 2 mm를 초과합니다")

    field = held_data.get("field_grip")
    if field is None:
        raise ValueError("기록된 그리퍼 파지 보정이 필요합니다")
    field = dict(field, prior_command_rad=field.get("prior_command_rad", field["command_rad"]),
                 airborne_anchor_rad=q[-1], command_rad=q[-1])
    pick_motion.check_load(field, q[-1], q[-1])
    held_data = dict(held_data, field_grip=field)

    origin = q.tolist()
    count = math.ceil((.55-origin[-1])/pick_motion.JAW_STEP)
    if not 0 < count < 250:
        raise ValueError("복구 시 그리퍼 열기 범위 초과")
    rows = [[*origin[:5], float(jaw)] for jaw in np.linspace(origin[-1], .55, count+1)[1:]]
    rows += [rows[-1]] * pick_motion.DWELL["RELEASE"]
    leg = dict(name="RELEASE", goal=rows[-1].copy(), commands=rows, start_command=origin)
    screen = pick_clearance.place_screen(engine, q, [leg], held_data,
                                         height_error_mm=supported_height_mm)
    # Preserve the surveyed board clearance if it is more restrictive.
    screen["effective_floor_mm"] = screen["floor_mm"] - max(height_error_mm, supported_height_mm)
    if screen["effective_floor_mm"] < MIN_BOARD_M * 1000:
        raise ValueError("복구 중 높이 보정 반영 작업판 여유 부족")

    issue = first_issue(np.arange(1, len(rows)+1)*pick_motion.DT, np.asarray(rows), q,
                        engine.low, engine.high, engine.steps, 30, engine.speeds)
    if issue:
        raise ValueError(f"드라이버 추종 사전 검사 {issue}")

    scene = pick_clearance.Scene(engine, held_data["cube"], height_error_mm=supported_height_mm,
                                 field_grip=field)
    scene.restore_attachment(held_data)
    scene.forward(q)
    address = scene.cube_address
    return dict(
        start=origin, origin=origin, low=engine.low.tolist(), high=engine.high.tolist(),
        legs=[leg], duration_s=len(rows)*pick_motion.DT, field_grip=field, screen=screen,
        height_error_mm=supported_height_mm,
        stationary_cube_center=scene.data.qpos[address:address+3].tolist(),
        stationary_cube_quat=scene.data.qpos[address+3:address+7].tolist(),
    )
