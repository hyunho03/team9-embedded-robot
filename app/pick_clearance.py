"""Static contact checks for the continuous picking route."""

import itertools
import math

import mujoco
import numpy as np

from direct_plan import MIN_BOARD_M
from elbow_correction import ELBOW, TICK
from pose_cycle import BIAS, hover_options, require_clearance


# Lower near the measured cube only. The normal 19/12 mm gates remain
# in force elsewhere. MIN_BOARD_M is Direct's existing 5 mm jaw limit.
PICK_ZONE_XY_M = .040
PICK_ZONE_Z_M = .045
PAD_RADIUS_M = .016
MAX_PAD_DEPTH_M = .0005
CONTACT_DISTANCE_M = .00001
MAX_CUBE_SHIFT_M = .002
CUBE_SHIFT_STEP_M = .00025
STAGES = {"READY", "PREGRASP", "CLOSE", "LIFT", "CARRY", "HOME"}
PLACE_STAGES = {"PLACE", "RELEASE"}
MAX_SETDOWN_GAP_M = .001
MAX_SETDOWN_XY_M = .002
# At the measured pick_bshbr14c arm pose, with the 25 mm cube shifted
# 2 mm toward the fixed pad, the model has shallow opposed contacts over
# .118 to .124 rad. Its midpoint is a geometry coordinate, never a command.
MODEL_CONTACT_RAD = 79*TICK


def _check_field_hold(grip, measured, command):
    from pick_motion import check_load
    check_load(grip, measured, command)
    if grip["model_rad"] != MODEL_CONTACT_RAD:
        raise ValueError("실측 파지용 모델 접촉각 불일치")


class Scene:
    def __init__(self, engine, cube, *, height_error_mm=0., empty=False, field_grip=None, board_workspace=False):
        self.env = engine.runner.env
        self.model = self.env.model
        self.data = mujoco.MjData(self.model)
        self.cube_geom = self.env._cube_geom_id
        self.cube_address = self.env._cube_qpos_address
        self.robot = self.env._robot_geoms
        self.floor_geom = self.env._floor_geom_id
        self.jaws = self.env._fixed_geoms | self.env._moving_geoms
        if not 0. <= height_error_mm <= 25.:
            raise ValueError("작업판 실측과 모델 사이 높이 편차가 0~25 mm 범위 밖입니다")
        self.height_error_mm = height_error_mm
        self.empty = empty
        meshes = []
        for geom in sorted(self.jaws):
            mesh = self.model.geom_dataid[geom]
            if mesh < 0:
                raise ValueError("집게 충돌 메시 누락")
            start = self.model.mesh_vertadr[mesh]
            end = start + self.model.mesh_vertnum[mesh]
            meshes.append(self.model.mesh_vert[start:end].astype(float))
        self.mesh_starts = np.cumsum([0]+[len(mesh) for mesh in meshes[:-1]])
        self.meshes = list(zip(sorted(self.jaws), meshes))
        self.moving_meshes = [i for i, (geom, _) in enumerate(self.meshes) if geom in self.env._moving_geoms]
        self.low, self.high = engine.low, engine.high
        x, y, yaw = np.asarray(cube, dtype=float)
        if board_workspace:
            from p2_alignment import model_to_board_xy
            bx, by = model_to_board_xy(x*1000, y*1000)
            xy_inside = 270.-1e-6 <= bx <= 330.+1e-6 and abs(by) <= 60.+1e-6
        else:
            xy_inside = .270 <= x <= .330 and abs(y) <= .060
        if not (xy_inside and -math.pi <= yaw <= math.pi):
            raise ValueError("파지 검사 큐브 좌표 범위 초과")
        mujoco.mj_kinematics(self.model, self.data)
        base = self.data.site_xpos[self.env.base_site_id]
        rotation = self.data.site_xmat[self.env.base_site_id].reshape(3, 3)
        if not np.allclose(rotation, np.eye(3), rtol=0., atol=1e-6):
            raise ValueError("파지 검사는 월드 축과 일치하는 베이스 모델이 필요합니다")
        self.half = self.env.cube_half_size
        self.field_grip = field_grip
        if field_grip is not None and (empty or abs(self.half-.0125) > 1e-9):
            raise ValueError("실측 파지 보정은 25 mm 큐브 전용입니다")
        self.cube_center = base + rotation @ [x, y, self.env.surface_z+self.half+height_error_mm/1000]
        self.cube_quat = np.array([math.cos(yaw/2), 0., 0., math.sin(yaw/2)])
        self.cube_local = None
        self.cube_rot_local = None
        self.corners = self.half*np.array(list(itertools.product((-1., 1.), repeat=3)))

    def forward(self, q):
        q = np.asarray(q, dtype=float)
        if (q.shape != (6,) or not np.isfinite(q).all()
                or np.any(q < self.low) or np.any(q > self.high)):
            raise ValueError("파지 경로 관절 한계 초과")
        d = self.data
        d.qpos[self.env.joint_qpos_addresses] = q
        address = self.cube_address
        d.qpos[address:address+3] = self.cube_center
        d.qpos[address+3:address+7] = self.cube_quat
        if self.cube_local is not None:
            mujoco.mj_kinematics(self.model, d)
            center, frame = self.tool()
            d.qpos[address:address+3] = center + frame @ self.cube_local
            mujoco.mju_mat2Quat(d.qpos[address+3:address+7],
                                (frame @ self.cube_rot_local).ravel())
        mujoco.mj_forward(self.model, d)

    def tool(self):
        d = self.data
        return (d.site_xpos[self.env.grasp_site_id],
                d.site_xmat[self.env.grasp_site_id].reshape(3, 3))

    def contacts(self, stage, allow_pad, *, movable_contact=None, clear_moving=False):
        """Accept shallow contacts near the two pad sites on opposite side faces."""
        d, env = self.data, self.env
        cube_center = d.geom_xpos[self.cube_geom]
        cube_frame = d.geom_xmat[self.cube_geom].reshape(3, 3)
        faces = [set(), set()]
        for contact in d.contact:
            if contact.dist > CONTACT_DISTANCE_M:
                continue
            a, b = int(contact.geom1), int(contact.geom2)
            if a not in self.robot and b not in self.robot:
                continue
            if self.cube_geom not in (a, b):
                if contact.dist <= 0.:
                    raise ValueError(f"{stage}: 팔 또는 집게의 비큐브 충돌")
                continue
            if self.empty:
                continue
            other = b if a == self.cube_geom else a
            fixed = other in env._fixed_geoms
            moving = other in env._moving_geoms
            if not allow_pad or not (fixed or moving):
                raise ValueError(f"{stage}: 큐브 접촉 또는 패드 침투 한계 위반")
            if moving and clear_moving:
                raise ValueError(f"{stage}: 열린 이동 패드가 큐브에 닿아 있습니다")
            point = cube_frame.T @ (contact.pos-cube_center)
            sign = 1 if a == self.cube_geom else -1
            normal = cube_frame.T @ (contact.frame[:3]*sign)
            axis = int(np.argmax(np.abs(normal)))
            face = 1 if normal[axis] > 0. else -1
            site = env.fixed_pad_site_id if fixed else env.moving_pad_site_id
            if (axis == 2 or abs(normal[axis]) < .65 or point[axis]*face < .007
                    or np.linalg.norm(contact.pos-d.site_xpos[site]) > PAD_RADIUS_M):
                raise ValueError(f"{stage}: 허용된 패드 옆면 접촉 아님")
            if contact.dist < -MAX_PAD_DEPTH_M:
                if (movable_contact is None or not moving or normal @ movable_contact > -.65
                        or contact.dist < -MAX_PAD_DEPTH_M-.0001):
                    raise ValueError(f"{stage}: 패드 침투 한계 위반")
            faces[0 if fixed else 1].add((axis, face))
        if movable_contact is not None:
            return any((axis, face) in faces[1] and movable_contact[axis]*face < -.65
                       for axis in (0, 1) for face in (-1, 1))
        if faces[0] and faces[1] and not any((axis, -face) in faces[1] for axis, face in faces[0]):
            raise ValueError(f"{stage}: 양쪽 패드가 서로 마주보는 면을 잡지 않음")
        return bool(faces[0] and faces[1])

    def attach(self, q):
        self.forward(q if self.field_grip is None else [*q[:5], MODEL_CONTACT_RAD])
        if not self.contacts("인양 시작", allow_pad=True):
            raise ValueError("인양 시작 자세에서 모델의 양쪽 패드 접촉 미확인")
        center, frame = self.tool()
        self.cube_local = frame.T @ (self.data.geom_xpos[self.cube_geom]-center)
        self.cube_rot_local = frame.T @ self.data.geom_xmat[self.cube_geom].reshape(3, 3)

    def restore_attachment(self, held_data):
        """Use the saved hand-relative pose after lift, never a fresh board pose."""
        local = np.asarray(held_data["center"], dtype=float)
        rotation = np.asarray(held_data["rotation"], dtype=float)
        if (local.shape != (3,) or not np.isfinite(local).all() or np.linalg.norm(local) > .050
                or rotation.shape != (3, 3) or not np.isfinite(rotation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0.)
                or not math.isclose(np.linalg.det(rotation), 1., abs_tol=1e-7)):
            raise ValueError("운반 기록의 큐브 상대 자세 오류")
        self.cube_local, self.cube_rot_local = local, rotation

    def measure(self, q, stage):
        if self.field_grip is None:
            return self._measure(q, stage)
        # Keep raw joint/travel limits, arm collisions, board gaps and cube
        # clearance. The nominal model jaw is wider than the observed pads.
        raw = self._measure(q, stage, require_opposed=False)
        jaw = MODEL_CONTACT_RAD
        if stage == "RELEASE":
            # Unload the held setpoint first, then interpolate to the original
            # open endpoint. The physical opening command is never modified.
            reference = self.field_grip["measured_rad"]
            jaw += max(0., q[-1]-reference)*(.55-jaw)/(.55-reference)
        checked = self._measure([*q[:5], jaw], stage)
        for key in ("floor_mm", "effective_floor_mm", "cube_mm"):
            checked[key] = min(checked[key], raw[key])
        return checked

    def _measure(self, q, stage, *, require_opposed=True):
        self.forward(q)
        d = self.data
        data_center = d.geom_xpos[self.cube_geom]
        cube_frame = d.geom_xmat[self.cube_geom].reshape(3, 3)
        tool_center, _ = self.tool()
        delta = tool_center-data_center
        held = self.cube_local is not None
        close = stage == "CLOSE"
        carry = stage == "CARRY"
        in_pick_zone = np.linalg.norm(delta[:2]) <= PICK_ZONE_XY_M and abs(delta[2]) <= PICK_ZONE_Z_M
        terminal_zone = (not self.empty and in_pick_zone
                         and (stage in ("PREGRASP", "CLOSE", "LIFT") or stage in PLACE_STAGES))
        opposed = self.contacts(stage, allow_pad=((close or stage == "RELEASE") and in_pick_zone) or held)
        if held and require_opposed and not opposed:
            raise ValueError(f"{stage}: 운반 중 모델의 양쪽 패드 접촉 미확인")
        floor = d.geom_xpos[self.floor_geom, 2] + self.model.geom_size[self.floor_geom, 2]
        # Transform each rigid mesh once instead of allocating a matrix per vertex.
        vertices = np.concatenate([mesh @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                                   for g, mesh in self.meshes])
        local = vertices-data_center
        if terminal_zone or held:
            local = local @ cube_frame
            extent = self.half
        else:
            extent = self.half*np.array([math.sqrt(2.), math.sqrt(2.), 1.])
        # Distance between the cube and each jaw mesh's enclosing box.
        # MuJoCo contact checks supply the near-field collision result.
        low = np.minimum.reduceat(local, self.mesh_starts, axis=0)
        high = np.maximum.reduceat(local, self.mesh_starts, axis=0)
        separation = np.maximum(0., np.maximum(low-extent, -extent-high))
        floor_mm = (float(vertices[:, 2].min())-floor)*1000
        gaps = np.linalg.norm(separation, axis=1)
        cube_mm = float(gaps.min())*1000
        effective_floor_mm = floor_mm-self.height_error_mm
        if effective_floor_mm+1e-9 < MIN_BOARD_M*1000:
            raise ValueError(f"{stage}: 높이 편차 반영 작업판 여유 {effective_floor_mm:.2f} mm, "
                             f"최소 {MIN_BOARD_M*1000:g} mm")
        if not terminal_zone and (held or self.empty):
            if floor_mm < 19.:
                raise ValueError(f"{stage}: 집게-작업판 {floor_mm:.2f} mm, 최소 19 mm")
        elif not terminal_zone:
            require_clearance(floor_mm, cube_mm, stage)
        if held:
            lowest = float((self.corners @ cube_frame.T + data_center)[:, 2].min())
            cube_floor = lowest-floor-self.height_error_mm/1000
            if cube_floor < -1e-6 or (carry and cube_floor < .012):
                raise ValueError(f"{stage}: 운반 큐브의 작업판 여유 부족 ({cube_floor*1000:.2f} mm)")
        pad_ids = [self.env.fixed_pad_site_id, self.env.moving_pad_site_id]
        model_tool_z = float((tool_center[2]-floor)*1000)
        return dict(floor_mm=float(floor_mm), cube_mm=None if self.empty else float(cube_mm),
                    moving_gap_mm=float(gaps[self.moving_meshes].min())*1000 if close else None,
                    opposed=opposed, effective_floor_mm=float(effective_floor_mm),
                    model_tool_z_mm=model_tool_z, tool_z_mm=model_tool_z-self.height_error_mm,
                    pad_z_mm=((d.site_xpos[pad_ids, 2]-floor)*1000-self.height_error_mm).tolist())

    def closing_direction(self):
        frame = self.data.geom_xmat[self.cube_geom].reshape(3, 3)
        sites = self.data.site_xpos
        delta = frame.T @ (sites[self.env.fixed_pad_site_id]-sites[self.env.moving_pad_site_id])
        axis = int(np.argmax(abs(delta[:2])))
        if np.linalg.norm(delta) < .010 or abs(delta[axis]) < .85*np.linalg.norm(delta):
            raise ValueError("패드 방향과 큐브 옆면 불일치")
        local = np.zeros(3)
        local[axis] = np.sign(delta[axis])
        return frame @ local, local


def screen(engine, start, legs, cube, *, held=False, height_error_mm=0., empty=False, field_grip=None,
           airborne=None, board_workspace=False):
    """Check a route and both nominal and quantized command geometry without motor I/O."""
    if not legs or any(leg["name"] not in STAGES for leg in legs):
        raise ValueError("파지 경로 구간 불일치")
    if board_workspace and (held or empty or [leg["name"] for leg in legs] != ["READY", "PREGRASP"]):
        raise ValueError("시연 작업판 범위는 열린 집게의 카메라 접근에만 적용합니다")
    if empty and (held or any(leg["name"] not in ("READY", "PREGRASP", "HOME") for leg in legs)):
        raise ValueError("빈 판 측정은 열린 집게의 접근만 허용합니다")
    if any(leg["name"] == "HOME" for leg in legs) and (not empty or len(legs) != 1):
        raise ValueError("빈 판 측정 종료 후에만 단독 복귀 허용")
    if airborne is not None:
        if (not held or empty or field_grip is None or airborne.get("field_grip") != field_grip
                or not np.array_equal(cube, airborne["cube"])):
            raise ValueError("공중 재개 시 저장된 파지 보정 또는 큐브 정보 불일치")
    if field_grip is not None:
        stages = ["CARRY"] if airborne is not None else ["LIFT", "CARRY"]
        if not held or [leg["name"] for leg in legs] != stages:
            raise ValueError("실측 파지 보정은 확인된 운반 경로 전용입니다")
        _check_field_hold(field_grip, start[-1], legs[0]["start_command"][-1])
    scene = Scene(engine, cube, height_error_mm=height_error_mm, empty=empty, field_grip=field_grip,
                  board_workspace=board_workspace)
    if airborne is not None:
        scene.restore_attachment(airborne)
        # Require opposed contact, original arm clearance and at least 12 mm
        # under the lowest cube corner at the *measured* restart pose.
        scene.measure(start, "CARRY")
    elif held:
        scene.attach(start)
    elif any(leg["name"] in ("LIFT", "CARRY") for leg in legs):
        raise ValueError("인양 경로는 실측 파지 자세에서 다시 계산합니다")
    min_floor, min_cube = math.inf, math.inf
    previous = np.asarray(start, dtype=float)
    held_command = np.asarray(legs[0].get("start_command", previous), dtype=float) if held else None
    if held and (held_command.shape != (6,) or not np.isfinite(held_command).all()):
        raise ValueError("운반 직전 지령 형식 오류")
    trim_ticks = 0
    for leg in legs:
        stage = leg["name"]
        if trim_ticks and stage != "CARRY":
            raise ValueError("어깨 보정 후 운반 전환 구간 누락")
        if stage == "CLOSE":
            _, _, minimum, result, _, _ = _close_trace(scene, previous, leg, clip=False)
            min_floor = min(min_floor, minimum["floor_mm"])
            min_cube = min(min_cube, minimum["cube_mm"])
            previous = np.asarray(leg["commands"][-1], dtype=float)
            continue
        rows = np.asarray(leg["commands"], dtype=float)
        path = np.vstack((previous, rows))
        if path.shape[1] != 6 or len(path) < 2 or not np.isfinite(path).all():
            raise ValueError(f"{stage}: 파지 경로 명령 없음 또는 형식 오류")
        if held and np.any(abs(rows[:, 5]-held_command[5]) > 1e-9):
            raise ValueError(f"{stage}: 운반 중 집게 명령 변경")
        if field_grip is not None and abs(leg["goal"][-1]-start[-1]) > 1e-9:
            raise ValueError(f"{stage}: 실측 파지 기준각 변경")
        if held and leg is legs[0]:
            path = np.vstack((previous, held_command, rows))
        count = max(1, math.ceil(np.max(abs(np.diff(path, axis=0)))/.004))
        dense = np.linspace(path[:-1], path[1:], count, endpoint=False, axis=1).reshape(-1, 6)
        dense = np.vstack((dense, path[-1]))
        poses = [dense, np.rint(dense/TICK)*TICK, np.asarray([leg["goal"]])]
        if "shoulder_trim_rad" in leg:
            trim = float(leg["shoulder_trim_rad"])
            if (stage != "LIFT" or not held or not 0. < trim <= engine.steps[1]
                    or abs(trim/TICK-round(trim/TICK)) > 1e-9):
                raise ValueError("인양 종단 어깨 보정 범위 초과")
            trim_ticks = round(trim/TICK)
            # The controller may stop after any encoder tick. Check the entire
            # stationary trim sweep from the held setpoint and nominal pose.
            for end in (path[-1], np.asarray(leg["goal"])):
                corrected = end.copy()
                corrected[1] -= trim
                sweep = np.linspace(end, corrected, trim_ticks+1)
                poses.extend((sweep, np.rint(sweep/TICK)*TICK))
        if (stage == "CARRY" and trim_ticks) or "trim_unwind_rows" in leg:
            n = leg.get("trim_unwind_rows")
            if (stage != "CARRY" or not trim_ticks or type(n) is not int or not 1 <= n <= len(rows)):
                raise ValueError("운반 시작 시 어깨 보정 해제 구간 오류")
            # Include every possible trim selected from live feedback. Index
            # zero is the final lifted command, index n the first unbiased row.
            decay = np.linspace(1., 0., n+1)
            for ticks in range(1, trim_ticks+1):
                variant = path[:n+1].copy()
                variant[:, 1] -= ticks*TICK*decay
                subdivisions = max(1, math.ceil(np.max(abs(np.diff(variant, axis=0)))/.004))
                sweep = np.linspace(variant[:-1], variant[1:], subdivisions,
                                    endpoint=False, axis=1).reshape(-1, 6)
                poses.extend((sweep, np.rint(sweep/TICK)*TICK))
            trim_ticks = 0
        if stage == "HOME":
            from pose_cycle import HOME_BIAS, HOME_EXTRA_TICKS
            nominal = dense.copy()
            nominal[:, ELBOW] += HOME_BIAS
            poses.append(nominal)
            plateau = dense[dense[:, ELBOW] == path[-1, ELBOW]]
            for n in range(1, HOME_EXTRA_TICKS+1):
                variant = plateau.copy()
                variant[:, ELBOW] -= n*TICK
                poses.extend((variant, np.rint(variant/TICK)*TICK))
        if stage == "READY":
            # READY is generated between a measured start and a biased goal.
            # Use the interpolation progress of an unaffected moving axis
            # when reconstructing the nominal elbow, including at startup.
            difference = dense[-1]-dense[0]
            axis = max((i for i in range(6) if i != ELBOW), key=lambda i: abs(difference[i]))
            if abs(difference[axis]) <= 1e-12:
                axis = ELBOW
            nominal = dense.copy()
            if abs(difference[axis]) > 1e-12:
                progress = np.clip((dense[:, axis]-dense[0, axis])/difference[axis], 0., 1.)
                nominal[:, ELBOW] += progress*BIAS
            poses.append(nominal)
        if stage == "PREGRASP":
            nominal = dense.copy()
            nominal[:, ELBOW] += BIAS
            poses.append(nominal)
        if stage == "PREGRASP":
            for option in hover_options(leg["goal"], path[-1])[1:]:
                variant = np.linspace(path[-1], option, 3)
                poses.extend((variant, np.rint(variant/TICK)*TICK))
        for q in np.unique(np.vstack(poses), axis=0):
            result = scene.measure(q, stage)
            min_floor = min(min_floor, result["floor_mm"])
            if not empty:
                min_cube = min(min_cube, result["cube_mm"])
        previous = path[-1]
    if trim_ticks:
        raise ValueError("인양 종단 어깨 보정 해제 경로 누락")
    if legs[-1]["name"] != "CLOSE":
        result = scene.measure(previous, legs[-1]["name"])
    return dict(floor_mm=min_floor, cube_mm=None if empty else min_cube,
                effective_floor_mm=min_floor-height_error_mm, height_error_mm=height_error_mm,
                terminal=result, held_model=held, empty=empty)


def measure(engine, q, cube, *, allow_pad=False, height_error_mm=0., empty=False):
    """Model estimate from one measured pose. It does not attest physical grasp."""
    return Scene(engine, cube, height_error_mm=height_error_mm, empty=empty).measure(
        q, "CLOSE" if allow_pad else "PREGRASP")


def field_grasp(engine, q, cube, *, height_error_mm, command_rad):
    """After operator confirmation, fit only the jaw coordinate, never an arm target."""
    grip = dict(measured_rad=float(q[-1]), command_rad=float(command_rad), model_rad=MODEL_CONTACT_RAD)
    _check_field_hold(grip, q[-1], command_rad)
    corrected = [*q[:5], MODEL_CONTACT_RAD]
    held = grasp_cube(engine, corrected, cube, height_error_mm=height_error_mm)
    scene = Scene(engine, held, height_error_mm=height_error_mm, field_grip=grip)
    if not scene.measure(q, "CLOSE")["opposed"]:
        raise ValueError("실측 보정 후 양쪽 패드 접촉 미확인")
    return held, grip


def grasp_cube(engine, q, cube, *, height_error_mm=0.):
    """Find a bounded post-close cube estimate compatible with both modeled pads."""
    scene = Scene(engine, cube, height_error_mm=height_error_mm)
    scene.forward(q)
    d, env = scene.data, scene.env
    yaw = float(cube[2])
    axes = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
    inward = d.site_xpos[env.fixed_pad_site_id, :2]-d.site_xpos[env.moving_pad_site_id, :2]
    projections = axes @ inward
    side = int(np.argmax(abs(projections)))
    if np.linalg.norm(inward) < .010 or abs(projections[side]) < .85*np.linalg.norm(inward):
        raise ValueError("인양 시작 자세의 패드 방향과 큐브 옆면 불일치")
    direction = axes[side]*np.sign(projections[side])
    original_center = scene.cube_center.copy()
    for shift_mm in np.linspace(0., 2., 9):
        delta = direction*shift_mm/1000
        scene.cube_center[:2] = original_center[:2]+delta
        try:
            if scene.measure(q, "CLOSE")["opposed"]:
                return [float(cube[0]+delta[0]), float(cube[1]+delta[1]), yaw]
        except ValueError:
            continue
    raise ValueError("큐브 중심을 고정 패드 쪽 최대 2 mm 옮겨도 모델의 양면 파지 미확인")


def limit_close(engine, start, leg, cube, *, height_error_mm=0., dwell=16, with_screen=False):
    """Clip an already planned closing ramp and optionally return its screen."""
    if leg["name"] != "CLOSE" or type(dwell) is not int or dwell < 1:
        raise ValueError("집게 닫기 경로 형식 오류")
    scene = Scene(engine, cube, height_error_mm=height_error_mm)
    rows, goal, minimum, terminal, reason, free_until_rad = _close_trace(scene, start, leg, clip=True)
    limited = dict(leg, goal=goal.tolist(), commands=rows+[rows[-1].copy() for _ in range(dwell)],
                   close_limit=reason, model_close=terminal, free_until_rad=free_until_rad)
    if not with_screen:
        return limited
    screened = dict(**minimum, effective_floor_mm=minimum["floor_mm"]-height_error_mm,
                    height_error_mm=height_error_mm, terminal=terminal, held_model=False, empty=False,
                    free_until_rad=limited["free_until_rad"])
    return limited, screened


def _close_trace(scene, start, leg, *, clip):
    """Replay hypothetical motion of the supported cube during jaw closure."""
    previous = np.asarray(start, dtype=float)
    measured = np.asarray(leg.get("measured_start", start), dtype=float)
    goal = np.asarray(leg["goal"], dtype=float)
    if any(x.shape != (6,) or not np.isfinite(x).all() for x in (previous, measured, goal)):
        raise ValueError("집게 닫기 관절값 형식 오류")
    observed_start = scene.measure(measured, "CLOSE")
    terminal = scene.measure(previous, "CLOSE")
    direction, local = scene.closing_direction()
    original = scene.cube_center.copy()
    center_index = 0
    max_index = round(MAX_CUBE_SHIFT_M/CUBE_SHIFT_STEP_M)
    minimum = {key: terminal[key] for key in ("floor_mm", "cube_mm")}
    rows = []
    reason = None
    free_until_rad = float(previous[5])
    free_prefix = min(observed_start["moving_gap_mm"], terminal["moving_gap_mm"]) > 0.
    # Adjacent sub-tick samples often map to exactly the same encoder pose.
    rounded_key, rounded_metrics = None, None
    # The arm is invariant across the stroke. Deduplicate these prefixes once.
    arms = list(dict.fromkeys(tuple(p[:5]) for p in (previous, measured, goal)))
    for row in leg["commands"]:
        q = np.asarray(row, dtype=float)
        if (q.shape != (6,) or not np.isfinite(q).all()
                or np.max(abs(q[:5]-previous[:5])) > 1e-9 or q[5] > previous[5]+1e-9):
            raise ValueError("집게 닫기에서는 팔 5축 고정 및 열린 방향 이동 금지")
        if np.array_equal(previous, q):
            continue
        count = max(1, math.ceil(abs(q[5]-previous[5])/.0005))
        accepted_center = center_index
        row_minimum = minimum.copy()
        try:
            for point in np.linspace(previous, q, count+1)[1:]:
                variants = [point, *[(*arm, point[5]) for arm in arms[1:]]]
                rounded = np.rint(point/TICK)*TICK
                variants.append(rounded)
                try:
                    metrics = [scene.measure(v, "CLOSE") for v in variants[:-1]]
                    key = center_index, rounded.tobytes()
                    if key != rounded_key:
                        rounded_metrics = scene.measure(rounded, "CLOSE")
                        rounded_key = key
                    metrics.append(rounded_metrics)
                except ValueError as ex:
                    if center_index == max_index:
                        raise
                    # A move is considered only when the closing pad touches
                    # the proper face at this position. The candidate motion
                    # and all pose variants must still pass the strict guard.
                    pushes = []
                    for variant in variants:
                        scene.forward(variant)
                        pushes.append(scene.contacts("CLOSE", allow_pad=True, movable_contact=local))
                    if not any(pushes):
                        raise ex
                    scene.cube_center[:] = original + direction * ((center_index+.5)*CUBE_SHIFT_STEP_M)
                    for variant in variants:
                        scene.measure(variant, "CLOSE")
                    center_index += 1
                    scene.cube_center[:] = original + direction * (center_index*CUBE_SHIFT_STEP_M)
                    metrics = [scene.measure(variant, "CLOSE") for variant in variants]
                for item in metrics:
                    for key in row_minimum:
                        row_minimum[key] = min(row_minimum[key], item[key])
                    # Fixed pad may already be near the cube at PREGRASP.
                    # Only moving-pad clearance indicates jaw closure contact.
                    if item["moving_gap_mm"] <= 0. or center_index:
                        free_prefix = False
                if free_prefix:
                    free_until_rad = float(point[5])
            # q is the final dense sample and therefore already has a screened
            # variant. Reuse it instead of forwarding the same pose again.
            row_terminal = metrics[0]
        except ValueError as exc:
            if not clip:
                raise
            reason = str(exc)
            scene.cube_center[:] = original + direction * (accepted_center*CUBE_SHIFT_STEP_M)
            break
        rows.append(q.tolist())
        previous = q
        minimum, terminal = row_minimum, row_terminal
        if clip and all(item["opposed"] for item in metrics):
            reason = "모델상 양쪽 패드 옆면 접촉 확인"
            break
    if not rows:
        raise ValueError(reason or "검사를 통과한 집게 닫기 명령 없음")
    goal = goal.copy()
    goal[5] = rows[-1][5]
    terminal["cube_shift_mm"] = float(np.linalg.norm(scene.cube_center-original)*1000)
    return rows, goal, minimum, terminal, reason, free_until_rad


def place_screen(engine, start, legs, held_data, *, height_error_mm=0.):
    """Inspect a vertical setdown or an independent, supported release."""
    stages = [leg["name"] for leg in legs]
    if stages not in (["PLACE"], ["RELEASE"]):
        raise ValueError("놓기와 열기 경로는 개별 검사합니다")
    stage = stages[0]
    leg = legs[0]
    field_grip = held_data.get("field_grip")
    if field_grip is not None:
        _check_field_hold(field_grip, start[-1], leg["start_command"][-1])
    scene = Scene(engine, held_data["cube"], height_error_mm=height_error_mm, field_grip=field_grip)
    scene.restore_attachment(held_data)
    scene.measure(start, "PLACE")
    d, cube = scene.data, scene.cube_geom
    initial_center = d.geom_xpos[cube].copy()
    support_top = (d.geom_xpos[scene.floor_geom, 2] + scene.model.geom_size[scene.floor_geom, 2]
                   + height_error_mm/1000)

    def bottom_gap():
        frame = d.geom_xmat[cube].reshape(3, 3)
        return float((scene.corners @ frame.T + d.geom_xpos[cube])[:, 2].min()-support_top)

    def require_support(gap):
        if not -1e-6 <= gap <= MAX_SETDOWN_GAP_M:
            raise ValueError(f"{stage}: 작업판 지지 높이 범위 밖 ({gap*1000:.2f} mm)")

    if stage == "RELEASE":
        require_support(bottom_gap())
        scene.cube_center = initial_center
        mujoco.mju_mat2Quat(scene.cube_quat, d.geom_xmat[cube])
        scene.cube_local = scene.cube_rot_local = None

    rows = np.asarray(leg["commands"], dtype=float)
    origin = np.asarray(leg.get("start_command", start), dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 6 or not len(rows) or not np.isfinite(rows).all():
        raise ValueError(f"{stage}: 잘못된 경로 명령")
    path = np.vstack((origin, rows))
    goal = np.asarray(leg["goal"], dtype=float)
    if stage == "RELEASE":
        if (np.any(abs(path[:, :5]-origin[:5]) > 1e-9)
                or np.any(np.diff(path[:, 5]) < -1e-9) or np.any(abs(goal[:5]-np.asarray(start)[:5]) > 1e-9)):
            raise ValueError("놓은 큐브에서 집게를 열 때 팔 위치 고정 필요")
    elif (np.any(abs(path[:, 5]-origin[5]) > 1e-9)
          or abs(goal[5]-(start[5] if field_grip is not None else origin[5])) > 1e-9):
        raise ValueError("내리는 동안 집게 명령 변경 금지")
    continuous = np.vstack((start, path))
    subdivisions = max(1, math.ceil(np.max(abs(np.diff(continuous, axis=0)))/.004))
    dense = np.linspace(continuous[:-1], continuous[1:], subdivisions, endpoint=False, axis=1).reshape(-1, 6)
    samples = np.vstack((dense, path[-1], goal))
    minimum = {"floor_mm": math.inf, "cube_mm": math.inf}
    for q in np.unique(np.vstack((samples, np.rint(samples/TICK)*TICK)), axis=0):
        current = scene.measure(q, stage)
        if np.linalg.norm(d.geom_xpos[cube, :2]-initial_center[:2]) > MAX_SETDOWN_XY_M:
            raise ValueError(f"{stage}: 큐브 옆밀림 거리 2 mm 초과")
        if bottom_gap() < -1e-6:
            raise ValueError(f"{stage}: 큐브가 높이 편차를 반영한 작업판과 겹칩니다")
        for key in minimum:
            minimum[key] = min(minimum[key], current[key])
    for q in (goal, np.rint(path[-1]/TICK)*TICK, path[-1]):
        terminal = scene.measure(q, stage)
        require_support(bottom_gap())
        if stage == "RELEASE":
            scene.contacts("집게 열림 확인", allow_pad=True, clear_moving=True)
    return dict(**minimum, effective_floor_mm=minimum["floor_mm"]-height_error_mm,
                terminal=terminal, cube_bottom_gap_mm=bottom_gap()*1000,
                height_error_mm=height_error_mm, held_model=stage == "PLACE")
