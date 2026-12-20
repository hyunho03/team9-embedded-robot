"""Kinematic recovery paths around a stationary and supported cube."""

import math

import mujoco
import numpy as np

import pick_carry as carry
from pick_clearance import MAX_PAD_DEPTH_M, PICK_ZONE_XY_M, PICK_ZONE_Z_M, Scene
from pick_path import _solve
import pose_cycle as cycle
from robot_io import _numbers


RETREAT_SPEED = .20
MAX_XY_DRIFT_M = .002
MAX_VERTICAL_BACKTRACK_M = .001
OPEN_TOLERANCE = .012


def _scene(engine, center, quat, height_error_mm):
    center = np.asarray(_numbers(list(center), 3, "stationary cube center"))
    quat = np.asarray(_numbers(list(quat), 4, "stationary cube rotation"))
    if abs(np.linalg.norm(quat)-1.) > 1e-6:
        raise ValueError("복구에 필요한 큐브 방향 기록이 잘못되었습니다")
    # The seed is the ordinary pick-zone scene. The observed cube is frozen
    # separately because it can be outside the pick zone after carrying.
    scene = Scene(engine, [.280, 0., 0.], height_error_mm=height_error_mm)
    if abs(scene.half-.0125) > 1e-9:
        raise ValueError("복구는 25 mm 큐브만 허용합니다")
    scene.cube_center = center
    scene.cube_quat = quat
    return scene


def _supported_scenes(engine, center, quat, height_error_mm):
    retained = _scene(engine, center, quat, height_error_mm)
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, retained.cube_quat)
    rotation = rotation.reshape(3, 3)
    if np.linalg.norm(rotation[2, :2]) < 1e-6 and rotation[2, 2] > 0.:
        return (retained,)
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    flat_quat = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
    flat_center = retained.cube_center.copy()
    # Preserve the lowest-corner support height while making the cube upright.
    flat_center[2] -= retained.half*(np.abs(rotation[2]).sum()-1.)
    return retained, _scene(engine, flat_center, flat_quat, height_error_mm)


def _away_from_fixed_pad(scene):
    pad = scene.data.site_xpos[scene.env.fixed_pad_site_id, :2]
    cube_axes = scene.data.geom_xmat[scene.cube_geom].reshape(3, 3)[:2, :2]
    face = (pad-scene.cube_center[:2]) @ cube_axes
    axis = int(np.argmax(np.abs(face)))
    direction = cube_axes[:, axis]*np.sign(face[axis])
    length = np.linalg.norm(direction)
    if length < 1e-6:
        raise ValueError("RETREAT: 고정 집게와 큐브의 분리 방향 확인 실패")
    return direction/length


def _dense(path):
    subdivisions = max(1, math.ceil(np.max(np.abs(np.diff(path, axis=0)))/.004))
    rows = np.linspace(path[:-1], path[1:], subdivisions, endpoint=False, axis=1)
    return np.vstack((rows.reshape(-1, 6), path[-1]))


def _clearance(sample, stage):
    cycle.require_clearance(sample["floor_mm"], sample["cube_mm"], stage)
    if sample["effective_floor_mm"] < 5.:
        raise ValueError(f"{stage}: 높이 보정 후 작업판 여유 5 mm 미만")


def _check_open_pose(scene, q):
    if abs(q[5]-.55) > OPEN_TOLERANCE:
        raise ValueError("RETREAT: 집게 열림 정착 필요")
    try:
        sample = scene.measure(q, "RELEASE")
    except ValueError as exc:
        # A new withdrawal can start with the moving jaw already clear.
        # Report the modeled overlap without confusing it with a new RELEASE.
        for contact in scene.data.contact:
            pair = (int(contact.geom1), int(contact.geom2))
            if (scene.cube_geom in pair and any(i in scene.jaws for i in pair)
                    and contact.dist < -MAX_PAD_DEPTH_M):
                pad = "고정" if any(i in scene.env._fixed_geoms for i in pair) else "이동"
                raise ValueError(f"RETREAT 출발 전 {pad} 패드와 저장된 큐브 모델 겹침 "
                                 f"{-1000*contact.dist:.2f} mm, 한계 {1000*MAX_PAD_DEPTH_M:.2f} mm. "
                                 "후퇴 명령 없음") from exc
        raise
    tool, _ = scene.tool()
    delta = tool-scene.cube_center
    if np.linalg.norm(delta[:2]) > PICK_ZONE_XY_M or abs(delta[2]) > PICK_ZONE_Z_M:
        raise ValueError("RETREAT: 열린 집게와 큐브의 현재 위치가 복구 범위를 벗어남")
    scene.contacts("RETREAT 시작", allow_pad=True, clear_moving=True)
    return sample


def check_open_pose(engine, start, stationary_cube_center, stationary_cube_quat, *, height_error_mm):
    """Check the transition from a settled encoder reading to the held .55 command."""
    q, _ = carry._start(engine, start, None)
    scenes = _supported_scenes(engine, stationary_cube_center, stationary_cube_quat, height_error_mm)
    end = q.copy()
    end[-1] = .55
    ticks = max(1, math.ceil(abs(q[-1]-end[-1])/cycle.TICK))
    for step in np.linspace(q, end, ticks+1):
        for scene in scenes:
            _check_open_pose(scene, step)


def _screen_retreat(scene, path, ik, source):
    bottom, gap = math.inf, math.inf
    settled = None
    dense = _dense(path)
    for trace in (dense, _dense(np.rint(path/cycle.TICK)*cycle.TICK),
                  np.rint(dense/cycle.TICK)*cycle.TICK):
        highest = source[2]
        for q in trace:
            xyz, _, _ = ik.forward(q[:5])
            if (np.linalg.norm(xyz[:2]-source[:2]) > MAX_XY_DRIFT_M
                    or xyz[2] < highest-MAX_VERTICAL_BACKTRACK_M):
                raise ValueError("RETREAT: 수직 경로 편차 또는 하강")
            highest = max(highest, xyz[2])
            # Permit only the shallow fixed-pad side contact allowed by the
            # supported release. The moving pad must stay clear.
            settled = scene.measure(q, "RELEASE")
            scene.contacts("RETREAT", allow_pad=True, clear_moving=True)
            bottom = min(bottom, settled["floor_mm"])
            gap = min(gap, settled["cube_mm"])
        _clearance(settled, "RETREAT 끝점")
    return dict(floor_mm=bottom, cube_mm=gap, effective_floor_mm=bottom-scene.height_error_mm,
                held_model=False)


def plan(engine, start, stationary_cube_center, stationary_cube_quat, *, height_error_mm,
         start_command=None, resume_open=False):
    """Retreat vertically with the gripper already open, holding its angle."""
    from advanced_pick_place.ee_policy import PoseKinematics

    q, command = carry._start(engine, start, start_command)
    if resume_open:
        if not np.array_equal(command, q) or not .55-OPEN_TOLERANCE <= q[-1] <= .55+cycle.TICK:
            raise ValueError("후퇴 재개는 열린 집게의 현재 실측값을 그대로 유지해야 합니다")
    elif abs(command[5]-.55) > cycle.TICK or np.max(np.abs(q[:5]-command[:5])) > OPEN_TOLERANCE:
        raise ValueError("RETREAT: 실측 자세와 열린 집게 유지 명령 불일치")
    scenes = _supported_scenes(engine, stationary_cube_center, stationary_cube_quat, height_error_mm)
    for scene in scenes:
        _check_open_pose(scene, q)
    # A separate resume assumes both pads are visibly clear. Do not add
    # the original automatic release's lateral separation maneuver.
    away = np.zeros(2) if resume_open else _away_from_fixed_pad(scenes[-1])
    ik = PoseKinematics(engine.runner.env)
    source, normal, distal = ik.forward(q[:5])
    last_error = None
    candidates = ((45, 0.),) if resume_open else (
        (45, 0.), (45, .5), (45, 1.), (45, 1.5), (35, 1.5), (55, 1.5))
    for rise_mm, outward_mm in candidates:
        try:
            waypoints = [q]
            for z_mm in (1, 2, *range(5, rise_mm+1, 5)):
                dz = z_mm/1000
                xyz = source + [0., 0., dz]
                # If required, separate the fixed pad while rising in the
                # first 2 mm, then continue straight up at the new XY.
                xyz[:2] += away*(outward_mm/1000*min(z_mm/2., 1.))
                arm = _solve(ik, np.r_[xyz, normal, distal], waypoints[-1][:5], engine.low, engine.high)
                if np.max(np.abs(arm-waypoints[-1][:5])) > .12:
                    raise ValueError("RETREAT: 역기구학 관절 변위 초과")
                waypoints.append(np.r_[arm, command[5]])
            leg = carry._leg(engine, "RETREAT", np.asarray(waypoints), command, RETREAT_SPEED, end_bias=0.)
            path = np.vstack((q, command, leg["commands"]))
            screens = [_screen_retreat(scene, path, ik, source) for scene in scenes]
            screen = dict(held_model=False, **{key: min(s[key] for s in screens)
                          for key in ("floor_mm", "effective_floor_mm", "cube_mm")})
            actual_rise_mm = float((ik.forward(path[-1, :5])[0][2]-source[2])*1000)
            if actual_rise_mm < rise_mm-3.:
                raise ValueError("RETREAT: 목표 수직 상승 거리 미달")
            return dict(start=q.tolist(), low=engine.low.tolist(), high=engine.high.tolist(),
                        origin=command.tolist(), legs=[leg], screen=screen,
                        rise_mm=actual_rise_mm, outward_mm=outward_mm,
                        duration_s=cycle.PERIOD*len(leg["commands"]))
        except ValueError as exc:
            last_error = exc
    raise ValueError(f"수직 후퇴 경로 확보 실패: {last_error}") from last_error


def screen_home(engine, start, legs, stationary_cube_center, stationary_cube_quat, *,
                height_error_mm):
    """Screen the original HOME path against the real cube position as well."""
    if len(legs) != 1 or legs[0]["name"] != "HOME":
        raise ValueError("정지 큐브 검사에는 HOME 단독 경로가 필요합니다")
    scenes = _supported_scenes(engine, stationary_cube_center, stationary_cube_quat, height_error_mm)
    commands = np.asarray(legs[0]["commands"], dtype=float)
    path = _dense(np.vstack((start, commands)))
    nominal = path.copy()
    nominal[:, cycle.ELBOW] += cycle.BIAS
    plateau = path[path[:, cycle.ELBOW] == commands[-1, cycle.ELBOW]]
    traces = [path, nominal]
    for ticks in range(1, cycle.HOME_EXTRA_TICKS+1):
        trim = plateau.copy()
        trim[:, cycle.ELBOW] -= ticks*cycle.TICK
        traces.append(trim)
    samples = np.unique(np.vstack((*traces, *(np.rint(t/cycle.TICK)*cycle.TICK for t in traces))), axis=0)
    floor = cube = math.inf
    for scene in scenes:
        for q in samples:
            sample = scene.measure(q, "HOME")
            _clearance(sample, "HOME")
            floor = min(floor, sample["floor_mm"])
            cube = min(cube, sample["cube_mm"])
    return dict(floor_mm=floor, cube_mm=cube, effective_floor_mm=floor-height_error_mm)
