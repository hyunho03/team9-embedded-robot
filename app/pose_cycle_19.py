"""P2 fixed-point round trip using two measured poses. Default: offline, no ROS.

The recorded arm poses are references. The open jaw stays open on return.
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
from elbow_correction import ELBOW, TICK, SETTLE_TOLERANCE
from fix6_motion import HOLD_AT
from robot_io import JOINTS, RobotIO, _numbers

ROOT, CONFIG = ruler.ROOT, ruler.CONFIG
STAGES = ("READY", "HOVER", "BACK_READY", "HOME")
PERIOD = direct.PERIOD
HOME_TOL = .02
FLOOR_THRESHOLD_MM = 19.0
# Bound the elbow command even for a stiff arm: reserve two encoder ticks
# inside the stock arrival tolerance. Check the full path with all three plants.
BIAS = SETTLE_TOLERANCE - 2*TICK
DWELL = (16, 40, 16, 16)


def reference(q, low, high, label):
    try:
        ruler.posture(q, low, high)
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc
    if not ruler.OPEN - SETTLE_TOLERANCE <= q[-1] <= ruler.OPEN:
        raise ValueError(f"{label}: 열린 집게 기준 {ruler.OPEN} rad에서 닫기 없이 도달할 수 없음")
    return list(q[:5]) + [ruler.OPEN]


def near(q, target, tol, label):
    for name, a, b in zip(JOINTS, q, target, strict=True):
        if not abs(a-b) <= tol:
            raise ValueError(f"{label}: {name} 편차 {a-b:+.6f} rad, 한계 {tol:g}")


def screen(env, engine, traces):
    import direct_plan as dp

    floor, gap, _ = dp.clearance(env, traces, engine.low, engine.high)
    if not (FLOOR_THRESHOLD_MM <= 1000*floor < math.inf and 12 <= 1000*gap < math.inf):
        raise ValueError(f"경로 여유 부족: 작업판 {floor*1000:.2f} mm, 큐브 {gap*1000:.2f} mm")
    return float(floor*1000), float(gap*1000)


def segment(source, target, speeds, first):
    """Continuous command at each stop. No re-arming or elbow launch at READY."""
    import numpy as np
    import direct_plan as dp

    end = np.array(target, dtype=float)
    end[ELBOW] -= BIAS
    times, rows = dp.trajectory(source, end, .45*speeds)
    # At initial torque engagement, take up sag only toward the screened
    # endpoint. No overshoot. The original lift-off envelope still applies.
    if first and source[ELBOW] > end[ELBOW]:
        rows[:, ELBOW] = np.maximum(end[ELBOW], source[ELBOW] - .5*speeds[ELBOW]*times)
    return rows


def simulate(engine, cube, legs):
    """Replay the complete powered cycle, including dwell and reverse travel."""
    import mujoco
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
    limits = [screen(env, engine, {"path": np.vstack((dense, path[-1])),
                                   "nominal": nominal, "ticks": rounded})]
    floor, gap, rise = dp.startup_screen(env, cube, start, paths[0], engine.low, engine.high, engine.steps)
    limits.append((float(floor*1000), float(gap*1000)))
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
            for index, (leg, rows) in enumerate(zip(legs, paths)):
                for cmd in ([start, *rows] if index == 0 else rows):
                    if np.any(abs(cmd-env.joint_positions) > engine.steps):
                        raise ValueError(f"{leg['name']} 모의 추종 한계 초과")
                    d.ctrl[env.actuator_ids] = np.rint(cmd/TICK)*TICK
                    for _ in range(env.frame_skip):
                        mujoco.mj_step(m, d)
                        if d.ncon:
                            contact = env._measure_contacts(d.xpos[env._cube_body_id],
                                                            d.xmat[env._cube_body_id].reshape(3, 3))
                            if contact[4] or contact[5]:
                                raise ValueError(f"{leg['name']} 모의 접촉 감지")
                    trace.append(env.joint_positions.copy())
                    if index < 2:
                        rise = max(rise, float(trace[-1][ELBOW]-start[ELBOW]))
                        if rise > ruler.RISE_LIMIT:
                            raise ValueError(f"접근 팔꿈치 상승 {rise:.6f} rad 초과")
                for q in trace[-3:]:
                    near(q, leg["goal"], SETTLE_TOLERANCE, leg["name"]+" 모의 정착")
            env.reset(seed=0, options={"cube_pose": cube})
            limits.append(screen(env, engine, {"dynamics": np.asarray(trace)}))
    finally:
        m.actuator_gainprm[motor] = gain
        m.actuator_biasprm[motor] = bias
    floor, gap = map(min, zip(*limits))
    if floor < FLOOR_THRESHOLD_MM or gap < 12:
        raise ValueError(f"초기 여유 부족: 작업판 {floor:.2f}, 큐브 {gap:.2f} mm")
    return dict(floor_mm=floor, cube_mm=gap, rise_rad=rise, duration_s=len(commands)*PERIOD)


def plan(engine, ready, home, actual, point, offset):
    import numpy as np
    from fix7_geometry import landmarks

    env = engine.runner.env
    cube, target = map(np.asarray, ruler.coordinates(point, offset))
    goal_ready = reference(ready, engine.low, engine.high, "READY")
    q = np.asarray(goal_ready)
    env.initial_joint_positions = q.copy()
    env.reset(seed=0, options={"cube_pose": cube})
    floor, gap = screen(env, engine, {"READY": q[None]})
    result = dict(ready=ready, home=home, ready_floor_mm=floor, ready_cube_mm=gap,
                  ready_grasp_mm=landmarks(env, goal_ready)["grasp"],
                  low=engine.low.tolist(), high=engine.high.tolist())
    if home is None:
        return result
    end = reference(home, engine.low, engine.high, "HOME")
    start = home if actual is None else actual
    reference(start, engine.low, engine.high, "START")
    near(start, home, HOME_TOL, "출발 자세와 HOME 기록 불일치")
    if max(abs(a-b) for a,b in zip(home[:5], ready[:5])) <= SETTLE_TOLERANCE:
        raise ValueError("HOME 과 READY 가 구분되지 않음")
    reasons = []
    for orientation, hover, _, _ in ruler._targets(engine.runner, q, cube, target,
                                                   engine.low, engine.high, None):
        goals = [goal_ready, hover.tolist(), goal_ready, end]
        prev = np.asarray(start)
        legs = []
        try:
            for i, goal in enumerate(goals):
                if abs(goal[4]-prev[4]) >= math.pi/2 or abs(goal[4]-start[4]) >= math.pi/2:
                    raise ValueError(f"{STAGES[i]} 손목 회전 90도 이상")
                rows = segment(prev, goal, engine.speeds, i == 0)
                prev = rows[-1].copy()
                rows = np.vstack((rows, np.tile(prev, (DWELL[i], 1))))
                legs.append(dict(name=STAGES[i], goal=goal, commands=rows.tolist()))
            env.initial_joint_positions = np.asarray(start, dtype=float)
            env.reset(seed=0, options={"cube_pose": cube})
            summary = simulate(engine, cube, legs)
            result.update(start=start, legs=legs, summary=summary, orientation=orientation,
                          pad_mm=ruler.pad_reference(landmarks(env, hover.tolist())))
            return result
        except ValueError as exc:
            reasons.append(f"{orientation}: {exc}")
    raise ValueError(" / ".join(reasons))


def from_captures(args, actual=None):
    from make_route import captured_joints
    from direct_plan import APP, PolicyRunner

    mapping = json.loads((CONFIG/"robot.v1.json").read_bytes())
    ready, rid = captured_joints(args.ready_zip, mapping)
    home = None
    if args.home_zip:
        home, hid = captured_joints(args.home_zip, mapping)
        if hid == rid:
            raise ValueError("HOME 및 READY 각각 독립적으로 정지 기록 필요")
    runner = PolicyRunner(APP/"motion_001")
    try:
        return plan(ruler.Engine(runner), ready, home, actual, args.point, args.offset)
    finally:
        runner.env.close()


def validate(result, actual, robot, profile):
    """Validate the worker's complete response again before permitting any motion."""
    if _numbers(result["start"], 6, "start") != tuple(actual):
        raise ValueError("계획 출발점 불일치")
    limits = result["low"], result["high"]
    ready = reference(result["ready"], *limits, "READY")
    reference(actual, *limits, "START")
    home = reference(result["home"], *limits, "HOME")
    near(actual, result["home"], HOME_TOL, "HOME")
    summary = result["summary"]
    if not (FLOOR_THRESHOLD_MM <= summary["floor_mm"] < math.inf
            and 12 <= summary["cube_mm"] < math.inf and 0 <= summary["rise_rad"] <= ruler.RISE_LIMIT):
        raise ValueError("검사한 동작 여유가 부족합니다")
    if [leg["name"] for leg in result["legs"]] != list(STAGES):
        raise ValueError("왕복 순서 오류")
    previous = list(actual)
    count = 0
    for i, (leg, expected) in enumerate(zip(result["legs"], (ready, None, ready, home))):
        goal = list(_numbers(leg["goal"], 6, "nominal"))
        if (expected is not None and goal != expected) or goal[-1] != ruler.OPEN:
            raise ValueError("저장된 자세 또는 열린 목표 불일치")
        robot.validate_target(goal)
        ruler.posture(goal, *limits)
        rows = leg["commands"]
        end = goal.copy()
        end[ELBOW] -= BIAS
        if len(rows) <= DWELL[i] or rows[-DWELL[i]-1:] != [end]*(DWELL[i]+1):
            raise ValueError("정착 명령 불일치")
        source_roll = previous[4]
        for row in rows:
            cmd = _numbers(row, 6, "cycle command")
            robot.validate_target(cmd)
            ruler.posture(cmd, *limits)
            if cmd[-1] < previous[-1] or cmd[-1] > ruler.OPEN:
                raise ValueError("집게 닫기 또는 과도한 벌림 금지")
            if max(abs(cmd[4]-r) for r in (actual[4], source_roll)) >= math.pi/2:
                raise ValueError("손목 회전 한계")
            for name, a, b, c, spec in zip(JOINTS, previous, cmd, end, robot.joints):
                cap = min(spec[-1], PERIOD * .5 * profile["max_vel_rad_s"][name])
                if abs(b-a) > cap+1e-9 or not min(a,c)-1e-9 <= b <= max(a,c)+1e-9:
                    raise ValueError(f"{name} 경로 방향 또는 속도 오류")
            previous = cmd
        count += len(rows)
    if summary["duration_s"] != count*PERIOD or count*PERIOD + 2 >= direct.TRIAL_SECONDS:
        raise ValueError("왕복 시간 한계 초과")


def follow(robot, result, check, record):
    """One torque session. Every leg must settle before another may begin."""
    start = result["start"]
    deadline = time.monotonic()+direct.TRIAL_SECONDS
    check()
    direct.validate_start_unchanged(start, ruler.session.fresh_start(robot, deadline))
    try:
        actual = robot.arm(checked_start=start, deadline=deadline)
        direct.validate_start_unchanged(start, actual)
        record("armed", joints_rad=actual)
        due = time.monotonic()
        stamp = None
        for index, leg in enumerate(result["legs"]):
            name, goal = leg["name"], leg["goal"]
            settled = 0
            print(name, flush=True)
            record("stage", name=name, goal_rad=goal)
            for n, command in enumerate(leg["commands"]):
                direct.wait_until(due, deadline)
                def guard(q, tick):
                    nonlocal stamp, settled
                    check()
                    ruler.posture(q, result["low"], result["high"])
                    if (type(tick) is not int or tick <= 0 or (stamp is not None and tick < stamp)
                            or not 0 <= robot.feedback_age() <= robot.max_age):
                        raise RuntimeError("잘못된 관절 피드백")
                    if index < 2 and q[ELBOW]-start[ELBOW] > ruler.RISE_LIMIT:
                        raise RuntimeError("접근 중 팔꿈치 상승 초과")
                    if abs(command[ELBOW]-q[ELBOW]) >= HOLD_AT:
                        raise RuntimeError("팔꿈치 추종 한계 초과")
                    if n >= len(leg["commands"])-DWELL[index] and tick != stamp:
                        ok = max(abs(a-b) for a,b in zip(q, goal)) <= SETTLE_TOLERANCE
                        settled = settled+1 if ok else 0
                    stamp = tick
                    if time.monotonic() >= min(due+PERIOD, deadline):
                        raise TimeoutError("명령 주기 초과")
                robot.send(command, before_publish=guard)
                sent = time.monotonic()
                if sent >= min(due+PERIOD, deadline):
                    raise TimeoutError("명령 전송 지연")
                due = sent+PERIOD
            if settled < 3:
                raise RuntimeError(f"{name} 정착 실패. 다음 구간 실행 금지")
            q = robot.read(timeout=0.)
            near(q, goal, SETTLE_TOLERANCE, name)
            record("arrived", name=name, joints_rad=q)
        check()
        ack = robot.hold_settled(goal, deadline)
        if not direct.observe_after_hold(robot, goal, deadline, record):
            raise RuntimeError("HOME 유지 확인 실패")
        robot.finish_settled_hold()
        record("cycle_completed", hold=ack)
        print("HOME 복귀 및 정착 확인. 토크는 유지됩니다.")
    finally:
        # On abort request a stationary hold only. Never start a return in cleanup.
        robot.stop()


def display(plan):
    print("READY 실측 중앙값 rad", plan["ready"])
    print("열린 집게 준비 위치 mm (모델)", plan["ready_grasp_mm"],
          f"판 여유 {plan['ready_floor_mm']:.2f} mm")
    if "legs" not in plan:
        print("준비 자세 단독 검사. HOME ZIP 추가 시 왕복 전체 검사.")
        return
    print("기록 HOME rad", plan["home"])
    print("실제 계획 출발 rad", plan["start"])
    for leg in plan["legs"]:
        print(leg["name"], [round(v, 6) for v in leg["goal"]])
    s = plan["summary"]
    print(f"왕복 {s['duration_s']:.2f} s | 모의 최소 여유 판 {s['floor_mm']:.2f} mm, "
          f"큐브 {s['cube_mm']:.2f} mm | 접근 팔꿈치 상승 {s['rise_rad']:.6f} rad")
    print("집게 열림 유지, 팔꿈치 명령 보상", round(-BIAS, 6), "rad",
          "고정 패드 기준 mm", ruler.pair(plan["pad_mm"]))


def live(args, record):
    fingerprints, hashes, expected, _ = ruler.preflight(record)
    for path in filter(None, (args.ready_zip, args.home_zip)):
        if not path.is_file():
            raise ValueError("정지 기록 ZIP을 지정하세요")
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
        if args.home_zip:
            direct.validate_measured_start(actual, robot)
        check()
        worker = [os.environ["POLICY_PYTHON"], "-B", str(Path(__file__).resolve()), "--worker",
                  "--ready-zip", str(args.ready_zip),
                  "--point", *map(str, args.point), "--offset", *map(str, args.offset)]
        if args.home_zip:
            worker.extend(["--home-zip", str(args.home_zip)])
        output = subprocess.run(worker, input=json.dumps(actual), text=True, stdout=subprocess.PIPE,
                                timeout=180, check=True)
        result = json.loads(output.stdout)
        check()
        display(result)
        if args.home_zip:
            validate(result, actual, robot, profile)
        if not args.execute:
            record("live_check", motor_output=False, joints_rad=actual, plan=result)
            print("장비 설정 및 무구동 검사 완료. 모터 출력 없음.")
            return
        record("cycle_plan", point=args.point, offset=args.offset, plan=result)
        print("고정점 mm", args.point, "보정 mm", args.offset, "자동 왕복, 상공에서 약 2초 정지.")
        if ruler.session.prompt("작업 영역·배선·정지 수단 확인 후 CYCLE 입력, Enter 취소 > ") != "CYCLE":
            record("cancelled", motor_output=False)
            return
        follow(robot, result, check, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--ready-zip", type=Path, required=True)
    parser.add_argument("--home-zip", type=Path)
    parser.add_argument("--point", nargs=2, type=float, default=[280., 0.])
    parser.add_argument("--offset", nargs=2, type=float, default=[0., 0.])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-live", action="store_true", help="Verify installation and feedback without arming")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(from_captures(args, json.loads(sys.stdin.read())), allow_nan=False))
        return
    if not args.execute and not args.check_live:
        result = from_captures(args)
        display(result)
        if "legs" in result and result["summary"]["duration_s"] + 2 >= direct.TRIAL_SECONDS:
            raise ValueError("왕복 시간 한계 초과")
        print("무구동 검사 완료. 모터 출력 없음.")
        return
    if not os.environ.get("POLICY_PYTHON") or (args.execute and (not args.home_zip or not sys.stdin.isatty())):
        parser.error("실행은 driver-python, HOME/READY 두 ZIP 및 대화형 터미널 필요")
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
                record("aborted", reason=str(exc) or type(exc).__name__)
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
