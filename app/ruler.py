"""Fixed board point calibration for fix7 P2. ROS coordinator and isolated policy worker.

Run from JetsonCube_V2 with bash jetson.sh driver-python ruler.py --point 280 0.
Default mode reads feedback and plans only. No vision, descent, close or home commands.
"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from types import SimpleNamespace

import direct_run as direct
import direct_session as session
import p2_alignment as align
from driver_profile import measure_feedback, validate_config_pair
from elbow_correction import ELBOW, MAX_TRIM, TICK
from robot_io import JOINTS, PREPARED_RAD, RobotIO, _numbers
from run_jetson import JsonProcess, TrialJournal

ROOT = direct.ROOT
CONFIG = ROOT / "config"
OPEN = PREPARED_RAD[-1]
STEP_MM = 2.0
MAX_OFFSET_MM = 12.0
PROTOCOL = "fix7_ruler_v1"
RISE_LIMIT = .023  # Same ceiling as direct_plan, independently checked on the ROS side.


def coordinates(board_mm, offset_mm):
    """P2 once for the obstacle. Translate only the grasp, in board axes."""
    x, y = _numbers(board_mm, 2, "board XY mm")
    dx, dy = _numbers(offset_mm, 2, "offset XY mm")
    if math.hypot(dx, dy) > MAX_OFFSET_MM + 1e-9:
        raise ValueError(f"보정 합계가 {MAX_OFFSET_MM:g} mm 초과. 기준점, 축, 패드와 P2 장착 상태 확인")
    cube = align.to_model([x / 1000, y / 1000, 0.])
    target = [cube[0] + (align.COS * dx + align.SIN * dy) / 1000,
              cube[1] + (-align.SIN * dx + align.COS * dy) / 1000]
    if not (.270 <= target[0] <= .330 and abs(target[1]) <= .060):
        raise ValueError("보정 목표가 모델 작업 범위를 벗어남")
    return cube, target


def pad_reference(points):
    """Expected fixed pad relative to the mark when the grasp site is centered."""
    fixed, grasp = (align.model_to_board_xy(*points[k][:2]) for k in ("fixed", "grasp"))
    return [a - b for a, b in zip(fixed, grasp)]


def correction(held, measured):
    """Signed pad-minus-mark mm. Derive from the last executed offset, never compound a typo."""
    actual = _numbers(measured, 2, "fixed pad XY mm")
    error = [a - b for a, b in zip(held["pad_mm"], actual)]
    if math.hypot(*error) > MAX_OFFSET_MM:
        raise ValueError("잔차 12 mm 초과. 패드·부호·배치부터 확인. 자동 누적 안 함")
    scale = STEP_MM / max(STEP_MM, math.hypot(*error))
    updated = [x + scale * e for x, e in zip(held["offset_mm"], error)]
    coordinates(held["board_mm"], updated)
    return error, updated


def posture(start, low, high):
    q = _numbers(start, 6, "feedback")
    if not any(q):
        raise ValueError("6축 피드백이 모두 0. 드라이버와 엔코더 확인")
    margins = [min(a - lo, hi - a) for a, lo, hi in zip(q, low, high)]
    violations = [
        f"{name} {a:.7f} rad, 허용 [{lo:.7f}, {hi:.7f}], 초과 {math.degrees(-m):.3f}°"
        for name, a, lo, hi, m in zip(JOINTS, q, low, high, margins) if m < 0
    ]
    if violations:
        raise ValueError("출발 관절 범위 초과. 영점·기구 자세 확인. " + " / ".join(violations))
    return dict(zip(JOINTS, map(float, margins)))


def _targets(runner, start, cube, target, low, high, held):
    """Use the first learned hover frame. Offset XY only, preserving height and jaw axes."""
    import numpy as np
    import direct_plan as dp

    runner.observation.fill(0.)
    runner.actor.last_context = runner.actor.last_segment = None
    prediction = runner.tick(dict(elapsed_s=0., initial_cube_pose=cube.tolist(), joints_rad=start.tolist()))
    predicted_open = prediction["goal_joints_rad"][-1]
    if prediction["segment"] != 0 or not math.isclose(predicted_open, OPEN, abs_tol=1e-6):
        raise ValueError("Expected the frozen open-hover landmark")
    # The policy's float32 output decodes as 0.4299999823. Use its exact declared
    # open command. Never close a measured gripper on the first approach.
    if held is None and start[-1] > OPEN:
        raise ValueError(f"출발 벌림 {start[-1]:.6f} rad > 열린 목표 {OPEN}. 닫기 명령 금지")
    base = runner.actor.targets[0, :9].astype(float, copy=True)
    base[:2] += target - cube[:2]
    base[2] += dp.EXTRA_HEIGHT_M
    ik = runner.actor.kinematics
    candidates = []
    for name, sign in (("original", 1), ("reversed", -1)):
        if held is not None and name != held["orientation"]:
            continue
        desired = base.copy()
        desired[3:6] *= sign
        for seed in (start[:5], [0., -.55, .85, .6, -1.5], [0., -.55, .85, .6, 1.5]):
            q = ik.solve(desired, np.asarray(seed))
            if not np.isfinite(q).all() or np.any((q < low[:5]+.03) | (q > high[:5]-.03)):
                continue
            xyz, normal, distal = ik.forward(q)
            error = float(np.linalg.norm(xyz - desired[:3]))
            if (not np.isfinite([xyz, normal, distal]).all() or error > .003
                    or np.linalg.norm(xyz[:2] - target) > .005
                    or np.linalg.norm(normal - desired[3:6]) > .10
                    or np.linalg.norm(distal - desired[6:9]) > .10):
                continue
            if any(np.max(abs(q - prev[1][:5])) < 1e-5 for prev in candidates):
                continue
            candidates.append((name, np.r_[q, OPEN], error, desired[:3]))
    if not candidates:
        raise ValueError("이 위치에서 관절 한계와 정확도 조건을 만족하는 IK 해 없음")
    return sorted(candidates, key=lambda c: (abs(c[1][4] - start[4]), np.linalg.norm(c[1] - start)))


def _adjustment(env, start, cube, goal, held, low, high, steps, speeds):
    """Check a small, powered, open-to-open move from an acknowledged hold.

    Preserve the previously acknowledged elbow trim. A fresh lift-off pulse or
    re-applying the measured position as a motor target would unload that trim.
    """
    import mujoco
    import numpy as np
    import direct_plan as dp

    previous = np.asarray(_numbers(held["command"], 6, "last held command"))
    nominal = np.asarray(_numbers(held["goal"], 6, "last nominal goal"))
    trim = nominal - previous
    if (previous[-1] != OPEN or not 0 <= trim[ELBOW] <= MAX_TRIM + 1e-9
            or np.any(np.delete(trim, ELBOW) != 0) or np.max(abs(start - nominal)) > direct.SETTLE_TOLERANCE
            or np.max(abs(goal - nominal)) > .04 or np.any(abs(previous - start) > steps)):
        raise ValueError("직전 정착 목표와 불일치하거나 미세 조정 관절 범위 초과")
    _, commands = dp.trajectory(previous, goal - trim, speeds * .15)
    commands = np.vstack([previous, commands])
    times = np.arange(1, len(commands)+1) * dp.PERIOD
    issue = dp.first_issue(times, commands, previous, low, high, steps, 30, speeds)
    if issue:
        raise ValueError(f"Driver adjustment check failed: {issue}")
    traces = {"command": commands, "nominal": commands + trim, "ticks": np.rint(commands/TICK)*TICK}
    # Evaluate both calibrated sag hypotheses from live feedback and the last
    # held command. The startup rise limit remains relative to the actual start.
    m, d = env.model, env.data
    motor = env.actuator_ids[ELBOW]
    gain, bias = m.actuator_gainprm[motor].copy(), m.actuator_biasprm[motor].copy()
    peak = 0.
    try:
        for kp, kv in dp.START_MODELS:
            env.reset(seed=0, options={"cube_pose": cube})
            m.actuator_gainprm[motor, 0] = kp
            m.actuator_biasprm[motor, 1:3] = [-kp, -kv]
            states = [start]
            for cmd in [previous, *commands, *([commands[-1]] * 20)]:
                if np.any(abs(cmd - env.joint_positions) > steps):
                    raise ValueError("미세 조정 모의 추종 오차 초과")
                d.ctrl[env.actuator_ids] = np.rint(cmd/TICK)*TICK
                for _ in range(env.frame_skip):
                    mujoco.mj_step(m, d)
                    if d.ncon:
                        contacts = env._measure_contacts(d.xpos[env._cube_body_id],
                                                        d.xmat[env._cube_body_id].reshape(3, 3))
                        if contacts[4] or contacts[5]:
                            raise ValueError("미세 조정 모의 접촉")
                    states.append(env.joint_positions.copy())
            trace = np.asarray(states)
            peak = max(peak, float(np.max(trace[:, ELBOW]) - start[ELBOW]))
            if peak > dp.RISE_LIMIT or np.max(abs(trace[-1] - goal)) > direct.SETTLE_TOLERANCE:
                raise ValueError(f"미세 조정 팔꿈치 상승/정착 한계 초과 ({peak:.5f} rad). 더 작은 보정 필요")
            traces[f"hold_{kp}"] = trace
    finally:
        m.actuator_gainprm[motor] = gain
        m.actuator_biasprm[motor] = bias
    env.reset(seed=0, options={"cube_pose": cube})
    floor, gap, _ = dp.clearance(env, traces, low, high)
    return dict(commands_rad=commands.tolist(), period_s=dp.PERIOD, goal_rad=goal.tolist(),
                summary=dict(stage="held_adjust", speed_fraction=.15, min_jaw_floor_mm=1000*floor,
                             min_cube_clearance_mm=1000*gap, peak_start_rise_rad=peak,
                             start_elbow_rise_limit_rad=dp.RISE_LIMIT, held_trim_rad=float(trim[ELBOW])))


class Engine:
    """Resident policy interpreter. No ROS imports or actuator access."""
    def __init__(self, runner):
        import numpy as np
        import direct_plan as dp

        self.runner = runner
        mapping = json.loads((CONFIG / "robot.v1.json").read_bytes())
        speeds = json.loads((CONFIG / "driver-speeds.json").read_bytes())
        self.speeds = np.array([speeds["max_vel_rad_s"][j] for j in JOINTS])
        if speeds["control_hz"] != 30 or not np.array_equal(self.speeds, [.35,.35,.35,.45,.55,.60]):
            raise ValueError("Requires the baseline fix7 driver")
        low, high, self.steps = dp.calibrated_limits(mapping)
        self.low = np.maximum(low, runner.env.joint_ranges[:, 0])
        self.high = np.minimum(high, runner.env.joint_ranges[:, 1])
        profile = json.loads((dp.APP/"direct_profile.json").read_bytes())
        self.source = profile["source"]
        self.residual = np.asarray(profile["residual_rad"], dtype=float)
        if (profile["schema"] != "direct_start_v1" or self.residual.shape != (21, 6)
                or not np.isfinite(self.residual).all() or np.any(abs(self.residual) >= self.steps)):
            raise ValueError("Invalid fix7 field residuals")

    def plan(self, start_rad, board_mm, offset_mm, held):
        import numpy as np
        import direct_plan as dp
        from fix7_geometry import landmarks

        posture(start_rad, self.low, self.high)
        start = np.array(start_rad, dtype=float)
        cube, target = map(np.asarray, coordinates(board_mm, offset_mm))
        env = self.runner.env
        env.initial_joint_positions = start.copy()
        env.reset(seed=0, options={"cube_pose": cube})
        floor, gap, _ = dp.clearance(env, {"start": start[None, :]}, self.low, self.high)
        if 1000*floor < align.FLOOR_THRESHOLD_MM:
            raise ValueError(f"출발 시 작업판 여유 {1000*floor:.2f} mm < {align.FLOOR_THRESHOLD_MM} mm")
        if held is not None:
            check_hold(held, start_rad, board_mm, offset_mm)
        reasons = []
        for orientation, goal, error, xyz in _targets(self.runner, start, cube, target, self.low, self.high, held):
            travel = math.degrees(goal[4]-start[4])
            if abs(travel) >= 90:
                reasons.append(f"{orientation} 손목 {travel:.2f}° (90° 미만 필요)")
                continue
            try:
                env.reset(seed=0, options={"cube_pose": cube})
                if held is None:
                    result = dp.checked_hover(env, start, cube, goal, error, xyz, self.low, self.high,
                                              self.steps, self.speeds, self.residual, self.source, True, True)
                else:
                    result = _adjustment(env, start, cube, goal, held, self.low, self.high, self.steps, self.speeds)
                summary = result["summary"]
                screen = align.motion_screen(summary, start, goal)
                if not screen["eligible"]:
                    raise ValueError(f"경로 최소 여유 {screen['model_floor_mm']:.3f} mm, "
                                     f"필요 {align.FLOOR_THRESHOLD_MM} mm. " + " ".join(screen["reasons"]))
                summary.update(orientation=orientation, cube_model_pose=cube.tolist(),
                               grasp_target_mm=(xyz*1000).tolist(), ik_error_mm=error*1000,
                               pad_mm=pad_reference(landmarks(env, goal.tolist())),
                               start_board_mm=1000*floor, start_cube_mm=1000*gap,
                               wrist_travel_deg=travel)
                return result
            except ValueError as exc:
                reasons.append(f"{orientation} {exc}")
        raise ValueError(" / ".join(reasons))

def serve():
    from direct_plan import APP, PolicyRunner
    from policy_runner import emit, POLICY_SHA256
    from fix7_geometry import landmarks

    runner = PolicyRunner(APP / "motion_001")
    try:
        engine = Engine(runner)
        emit(dict(protocol=PROTOCOL, pid=os.getpid(), policy=POLICY_SHA256,
                  low=engine.low.tolist(), high=engine.high.tolist()))
        for line in sys.stdin:
            request = json.loads(line)
            seq = request.pop("seq")
            try:
                if "settled_rad" in request:
                    result = landmarks(runner.env, request["settled_rad"])
                else:
                    result = engine.plan(**request)
            except (ValueError, RuntimeError) as exc:
                emit(dict(seq=seq, rejected=str(exc)))
            else:
                emit(dict(seq=seq, result=result))
    finally:
        runner.env.close()


class Planner:
    def __init__(self, interpreter):
        self.interpreter = interpreter
        self.seq = 0

    def __enter__(self):
        self.child = JsonProcess(self.interpreter, str(Path(__file__).resolve()), "--planner")
        try:
            self.meta = self.child.receive(60.)
            if self.meta["protocol"] != PROTOCOL or self.meta["pid"] != self.child.proc.pid:
                raise RuntimeError("Wrong planner process")
            return self
        except BaseException:
            self.child.close()
            raise

    def __exit__(self, *_):
        self.child.close()

    def check(self):
        if self.child.proc.poll() is not None:
            raise RuntimeError("보정 계획기 종료. 세션 재시작 필요")

    def request(self, **data):
        self.check()
        self.seq += 1
        reply = self.child.request(dict(seq=self.seq, **data), timeout=30.)
        if reply["seq"] != self.seq:
            raise RuntimeError("Wrong planner response")
        if "rejected" in reply:
            raise ValueError(reply["rejected"])
        return reply["result"]

    def plan(self, start_rad, board_mm, offset_mm, held):
        return self.request(start_rad=start_rad, board_mm=board_mm, offset_mm=offset_mm, held=held)


def check_hold(held, current, board_mm, offset_mm):
    if held["board_mm"] != board_mm or not held.get("command"):
        raise ValueError("고정점 또는 직전 정착 명령 확인 불가. 재접근 금지")
    direct.validate_start_unchanged(held["measured"], current)
    distance = math.dist(offset_mm, held["offset_mm"])
    if not 1e-6 < distance <= STEP_MM + 1e-9:
        raise ValueError(f"직전 실행값에서 0 초과 {STEP_MM:g} mm 이하로만 조정 가능")


def validate_adjustment(plan, held, robot, profile):
    commands, summary = plan["commands_rad"], plan["summary"]
    goal = _numbers(plan["goal_rad"], 6, "adjustment goal")
    previous = held["command"]
    if (summary["stage"] != "held_adjust" or summary["orientation"] != held["orientation"]
            or summary["speed_fraction"] != .15 or summary["start_elbow_rise_limit_rad"] != RISE_LIMIT
            or plan["period_s"] != direct.PERIOD or not 2 <= len(commands) <= 100
            or commands[0] != previous or goal[-1] != OPEN
            or max(abs(a-b) for a,b in zip(goal, held["goal"])) > .04):
        raise ValueError("Invalid held adjustment")
    robot.validate_target(goal)
    expected = list(goal)
    trim = held["goal"][ELBOW] - previous[ELBOW]
    expected[ELBOW] -= trim
    if not 0 <= trim <= MAX_TRIM + 1e-9 or commands[-1] != expected:
        raise ValueError("Unverified elbow trim")
    for row in commands:
        q = _numbers(row, 6, "adjustment command")
        robot.validate_target(q)
        if q[-1] != OPEN:
            raise ValueError("Gripper command changed")
        for name, a, b, end in zip(JOINTS, previous, q, expected):
            limit = profile["max_vel_rad_s"][name] * .15 * direct.PERIOD
            if abs(b-a) > limit+1e-9 or not min(a,end)-1e-9 <= b <= max(a,end)+1e-9:
                raise ValueError(f"Unverified adjustment step: {name}")
        previous = q
    return commands, goal, summary


class ApproachSettle(direct.ElbowSettle):
    """Require a stationary command long enough for hold_settled even without trim."""

    def update(self, measured, stamp_ns, elapsed, age):
        command = super().update(measured, stamp_ns, elapsed, age)
        self.settled = self.settled and elapsed >= .25
        return command


class HeldSettle:
    """Keep trim constant. Require fresh feedback in the nominal goal band."""
    trigger = 0.
    settled = False
    count = 0

    def __init__(self, command, goal, start):
        self.command, self.goal, self.start = command, goal, start

    def update(self, measured, stamp, elapsed, age):
        if (type(stamp) is not int or stamp < self.stamp or not 0 <= age <= .25
                or measured[ELBOW] - self.start[ELBOW] > RISE_LIMIT):
            raise RuntimeError("미세 조정 정착 피드백 또는 팔꿈치 한계 초과")
        if stamp != self.stamp:
            self.stamp = stamp
            ok = max(abs(a-b) for a,b in zip(measured, self.goal)) <= direct.SETTLE_TOLERANCE
            self.count = self.count + 1 if ok else 0
            self.settled = self.count >= 3 and elapsed >= .25
        return self.command


def execute_held(rig, start, commands, goal, adjusting, deadline, record):
    """Use fix7 pacing on approach. Always require an acknowledged stationary setpoint."""
    robot = rig.robot
    if time.monotonic() + direct.PERIOD*len(commands) + direct.SETTLE_SECONDS + 2 >= deadline:
        raise TimeoutError("동작 및 정착 시간 부족")
    if adjusting:
        settle = HeldSettle(commands[-1], goal, start)
    else:
        bounds = list(zip(*[(lo, hi, step) for _, _, lo, hi, step in robot.joints]))
        settle = ApproachSettle(start, goal, bounds, rig.running["max_vel_rad_s"]["elbow_flex"],
                                robot.max_age, enabled=True)
    try:
        actual = robot.arm(checked_start=start, deadline=deadline)
        record("torque_acknowledged", joints_rad=actual)
        direct.follow_plan(robot, commands, goal, deadline, record,
                           elbow=settle, start_elbow_rad=start[ELBOW], start_elbow_rise_limit_rad=RISE_LIMIT,
                           adaptive_start=None if adjusting else start, health_check=rig.planner.check)
        ack = robot.hold_settled(goal, deadline)
        record("direct_settled_hold_ack", **ack)
        if not direct.observe_after_hold(robot, goal, deadline, record):
            raise RuntimeError("정착 후 목표 유지 확인 실패")
        robot.finish_settled_hold()
        record("finished", reason="direct_hover_reached", hold_acknowledged=True)
        return list(_numbers(ack["command"], 6, "hold command"))
    finally:
        robot.stop()


def read_start(rig, record):
    start = session.fresh_start(rig.robot, time.monotonic()+1.)
    record("feedback", joints_rad=start, feedback_stamp_ns=rig.robot.feedback_stamp())
    margins = posture(start, rig.planner.meta["low"], rig.planner.meta["high"])
    direct.validate_measured_start(start, rig.robot)
    name = min(margins, key=margins.get)
    print("실측 rad", [round(q, 6) for q in start], f"최소 여유 {name} {math.degrees(margins[name]):.2f}°")
    return start


def attempt(rig, board_mm, offset_mm, held, execute, record):
    rig.check()
    coordinates(board_mm, offset_mm)
    start = read_start(rig, record)
    if held is not None:
        check_hold(held, start, board_mm, offset_mm)
    plan = rig.planner.plan(start, board_mm, offset_mm, held)
    if held is None:
        commands, goal, summary = direct.validate_plan(plan, start, rig.robot, rig.running, True)
        if (summary.get("stage") != "open_hover" or summary.get("fix6") is not True
                or summary["speed_fraction"] != .5 or summary["start_elbow_rise_limit_rad"] != RISE_LIMIT):
            raise ValueError("Invalid fix7 approach")
    else:
        commands, goal, summary = validate_adjustment(plan, held, rig.robot, rig.running)
    if getattr(rig, "orientation", None) not in (None, summary["orientation"]):
        raise ValueError("저장한 손목 방향과 다른 경로. 다른 자세에 같은 보정값 적용 금지")
    screen = align.motion_screen(summary, start, goal)
    if not screen["eligible"] or not (12 <= summary["min_cube_clearance_mm"] < math.inf):
        raise ValueError("상공 여유 또는 손목 검사 실패")
    record("plan", board_mm=board_mm, offset_mm=offset_mm, start_rad=start, plan=plan)
    print(f"{summary['stage']} | 기준점 {board_mm} mm | 보정 {pair(offset_mm)} mm | "
          f"최소 여유 판 {summary['min_jaw_floor_mm']:.2f}, 큐브 {summary['min_cube_clearance_mm']:.2f} mm")
    print("목표 rad", [round(q, 6) for q in goal], f"손목 이동 {screen['wrist_travel_deg']:+.2f}°",
          f"예상 고정 패드 기준 {pair(summary['pad_mm'])} mm")
    if not execute:
        record("plan_only", motor_output=False)
        print("CHECK 통과. 모터 출력 없음")
        return held
    if session.prompt("고정점·경로·정지 수단 확인, 작업 구역 비움. MOVE 입력 시 상공 이동, Enter 취소 > ") != "MOVE":
        record("cancelled", motor_output=False)
        return held
    deadline = time.monotonic() + direct.TRIAL_SECONDS
    rig.check()
    current = read_start(rig, record)
    direct.validate_start_unchanged(start, current)
    if held is not None:
        check_hold(held, current, board_mm, offset_mm)

    # Once arming starts, any failure ends this session. No automatic retry.
    try:
        acknowledged = execute_held(rig, start, commands, goal, held is not None, deadline, record)
        measured = read_start(rig, record)
        if max(abs(q-g) for q,g in zip(measured, goal)) > direct.SETTLE_TOLERANCE:
            raise RuntimeError("정착 후 관절 오차 초과")
        geometry = rig.planner.request(settled_rad=measured)
        state = dict(board_mm=board_mm, offset_mm=offset_mm, orientation=summary["orientation"],
                     goal=list(goal), command=acknowledged, measured=measured, pad_mm=pad_reference(geometry))
        rig.orientation = state["orientation"]
        record("settled", state=state, model_mm=geometry)
        print(f"정착. 고정 패드 안쪽 중심의 목표 상대 위치 {pair(state['pad_mm'])} mm")
        return state
    except Exception as exc:
        raise RuntimeError(f"구동 또는 정착 확인 중단. 현장 상태 확인 필요. {exc}") from exc


def pair(xy):
    return f"({xy[0]:+.2f}, {xy[1]:+.2f})"


def preflight(record):
    """Validate only the installed rig, fixed transform and motion assets used here."""
    mapping = CONFIG / "robot.v1.json"
    driver = CONFIG / "driver.joints.yaml"
    speeds = CONFIG / "driver-speeds.json"
    camera = CONFIG / "camera.json"
    policy = ROOT / "app/motion_001/policy.npz"
    paths = (driver, speeds, mapping, camera, ROOT/"app/direct_profile.json",
             policy, Path(align.__file__).resolve())
    fingerprints = {p: signature(p) for p in paths}
    hashes = {p: direct.digest(p) for p in paths}
    config = json.loads(mapping.read_bytes())
    binding = config["commissioning"]
    if (config["calibrated"] is not True or binding["driver_config_sha256"] != hashes[driver]
            or binding["policy_sha256"] != hashes[policy] or binding["camera_config_sha256"] != hashes[camera]
            or binding.get("rig_id") != "team9-lab-rig"):
        raise ValueError("설치된 로봇 설정과 등록 정보 불일치")
    # P2 came from this rig's two measurements. Do not open a camera or load YOLO.
    align.require_camera(hashes[camera])
    expected = validate_config_pair(driver, speeds)
    from driver_profile import read_yaml
    settings = read_yaml(driver)
    for name, row in config["joints"].items():
        if (row["sign"] != 1 or row["offset_rad"] != 0
                or [row["min_rad"], row["max_rad"]] != settings["limit_rad"][name]):
            raise ValueError(f"P2 실측 관절 매핑과 다른 설정 {name}")
    if expected["profile"] != "baseline":
        raise ValueError("Requires baseline driver")
    identity = dict(schema=PROTOCOL, rig=binding["rig_id"], hashes={p.name: h for p,h in hashes.items()})
    record("initial_configuration", identity=identity)
    return fingerprints, hashes, expected, identity


def signature(path):
    st = path.stat()
    return st.st_ino, st.st_size, st.st_mtime_ns


def endpoint(robot):
    states = robot._node.get_publishers_info_by_topic(robot.feedback_topic)
    if len(states) != 1 or not any(states[0].endpoint_gid):
        raise RuntimeError("단일 드라이버 피드백 발행자를 확인할 수 없음")
    return bytes(states[0].endpoint_gid)


def save(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as out:
        json.dump(data, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    Path(out.name).replace(path)


def restore(path, identity, board):
    data = json.loads(path.read_bytes())
    if data["identity"] != identity or data["board_mm"] != board:
        raise ValueError("저장된 장비·설정 또는 고정점이 다름")
    xy = list(_numbers(data["offset_mm"], 2, "saved XY mm"))
    coordinates(board, xy)
    orientation = data["orientation"]
    if orientation not in (None, "original", "reversed"):
        raise ValueError("알 수 없는 손목 방향")
    return xy, orientation


HELP = """STATUS 현재 자세   CHECK 무구동 계획   GO 계획 후 MOVE 별도 승인
MEASURE x y  고정 패드 중심 − 기준점(mm) 입력, 다음 보정값 계산
VERIFY x y   잔차만 기록   SET x y  총 보정값 지정   READY 현장 복귀 후 새 출발점 검사
SAVE 저장   LOAD 불러오기   RESET 보정값 0   QUIT 세션 종료 (토크 해제 아님)"""


def interact(rig, board, execute, identity, logs, record):
    held = None
    xy = [0., 0.]
    saved = logs / "ruler_offset.json"
    ready = logs / "ruler_start.json"
    print("고정점", board, "mm, yaw 0°. 로봇 뒤에서 전방 +X, 왼쪽 +Y. 열린 집게 상공 전용.")
    print("실물 출력 가능" if execute else "무구동 전용", "| 이전 보정은 LOAD로만 적용")
    print(HELP)
    while True:
        parts = session.prompt(f"보정 {pair(xy)} mm > ").split()
        if not parts:
            continue
        cmd, *args = parts
        cmd = cmd.upper()
        if cmd == "QUIT" and not args:
            return
        rig.check()
        try:
            if cmd in ("SET", "MEASURE", "VERIFY"):
                values = list(_numbers([float(v) for v in args], 2, "XY mm"))
                if cmd == "SET":
                    coordinates(board, values)
                    xy = values
                else:
                    if held is None:
                        raise ValueError("먼저 상공 이동 후 정착 필요")
                    direct.validate_start_unchanged(held["measured"], read_start(rig, record))
                    error = [a-b for a,b in zip(held["pad_mm"], values)]
                    record("measurement", operation=cmd, measured_pad_mm=values, held=held,
                           target_minus_actual_mm=error, distance_mm=math.hypot(*error))
                    print(f"목표 − 실측 {pair(error)} mm | 거리 {math.hypot(*error):.2f} mm")
                    if cmd == "MEASURE":
                        _, xy = correction(held, values)
                        print(f"다음 보정 {pair(xy)} mm. 자동 이동 없음")
            elif args:
                raise ValueError("명령 형식 확인")
            elif cmd == "STATUS":
                q = read_start(rig, record)
                print("축 순서", " ".join(JOINTS))
                if ready.is_file():
                    ref = json.loads(ready.read_bytes())
                    if ref["identity"] == identity and ref["board_mm"] == board:
                        print("이전 CHECK 통과 출발각 대비 차이(°), 명령 아님",
                              [round(math.degrees(a-b), 2) for a,b in zip(q, ref["start_rad"])])
            elif cmd == "READY":
                # A site-approved reposition must already have happened outside this tool.
                # Drop old hold state only after a full new approach plans without motion.
                attempt(rig, board, xy, None, False, record)
                held = None
                save(ready, dict(identity=identity, board_mm=board, start_rad=record.last_joints))
            elif cmd in ("CHECK", "GO"):
                if cmd == "GO" and not execute:
                    raise ValueError("무구동 세션. GO 사용 불가")
                held = attempt(rig, board, xy, held, cmd == "GO", record)
                if cmd == "CHECK" and held is None:
                    save(ready, dict(identity=identity, board_mm=board, start_rad=record.last_joints))
                    print("비교용 출발각 저장. 복귀 명령 없음")
            elif cmd == "RESET":
                xy = [0., 0.]
                if held is None:
                    rig.orientation = None
            elif cmd == "SAVE":
                orientation = held["orientation"] if held else getattr(rig, "orientation", None)
                save(saved, dict(identity=identity, board_mm=board, offset_mm=xy, orientation=orientation))
                print("저장", saved, "고정점 전용. 일반 세션 미적용")
            elif cmd == "LOAD":
                if not saved.is_file():
                    raise ValueError("저장된 보정값 없음")
                loaded, orientation = restore(saved, identity, board)
                if held and orientation not in (None, held["orientation"]):
                    raise ValueError("저장된 손목 방향 불일치")
                xy = loaded
                rig.orientation = held["orientation"] if held else orientation
            else:
                print(HELP)
                continue
            record("operator_action", command=cmd, board_mm=board, offset_mm=xy)
        except ValueError as exc:
            record("rejected", command=cmd, reason=str(exc))
            print("거부", exc)


def run(options, logs, record):
    board = options.point
    coordinates(board, [0., 0.])
    fingerprints, hashes, expected, identity = preflight(record)
    os.environ["JETSON_CUBE_DRIVER_CONFIG"] = str(CONFIG / "driver.joints.yaml")
    with RobotIO(CONFIG/"robot.v1.json", enable_motion=options.execute) as robot:
        running = direct.verify_driver(robot, hashes, expected, record)
        if running.get("fix4_settled_hold") is not True:
            raise RuntimeError("fix7 정착 유지 지원 드라이버 필요")
        robot.prepare_settled_hold()
        gid = endpoint(robot)
        info = measure_feedback(robot, 2.)
        record("initial_feedback", **info)
        print(f"드라이버 {running['control_hz']} Hz, 피드백 {info['observed_publish_hz']:.1f} Hz")
        if info["maximum_interval_s"] > robot.max_age:
            raise RuntimeError("초기 피드백 간격 초과")
        with Planner(os.environ["POLICY_PYTHON"]) as planner:
            if planner.meta["policy"] != identity["hashes"]["policy.npz"]:
                raise RuntimeError("등록된 motion_001 불일치")

            def check():
                planner.check()
                if endpoint(robot) != gid:
                    raise RuntimeError("드라이버 교체 감지. 다시 시작 필요")
                for path, original in fingerprints.items():
                    if signature(path) != original:
                        raise RuntimeError(f"설정 변경 감지. 다시 시작 필요 {path.name}")

            rig = SimpleNamespace(robot=robot, running=running, planner=planner, check=check)
            check()
            try:
                read_start(rig, record)
            except ValueError as exc:
                print("출발 차단", exc)
            interact(rig, board, options.execute, identity, logs, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--point", type=float, nargs=2, required=True, metavar=("X_MM", "Y_MM"))
    parser.add_argument("--execute", action="store_true", help="Enable GO with separate MOVE approval")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("대화형 터미널 필요")
    import fcntl
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    with (logs/".trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.NamedTemporaryFile("w", encoding="utf8", dir=logs, prefix="ruler_",
                                         suffix=".jsonl", delete=False) as stream:
            print("로그", stream.name, flush=True)
            record = TrialJournal(stream)
            try:
                run(args, logs, record)
            except BaseException as exc:
                record("aborted", reason=str(exc) or type(exc).__name__)
                raise
            finally:
                record("closed")
                print("세션 종료. 토크와 실제 정지 상태는 별도 확인.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--planner"]:
        serve()
    else:
        def interrupt(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, interrupt)
        try:
            main()
        except (KeyboardInterrupt, EOFError):
            sys.exit(130)
        except Exception as error:
            print("중단", error, file=sys.stderr)
            sys.exit(1)
