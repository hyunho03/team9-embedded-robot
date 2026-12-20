"""One encoder-paced move to the captured HOME. No policy inference or camera."""

import argparse
from contextlib import contextmanager, nullcontext
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import time

from home_tracker import GRIP_DRIFT_RAD, HomeTracker, PERIOD_S, TRACKING_LIMIT_RAD
import pick_cycle as pick
import pose_cycle as cycle
from robot_io import JOINTS, RobotIO, _numbers
import ruler


def geometry_server():
    """Only the separate geometry interpreter needs NumPy and MuJoCo."""
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    from policy_runner import emit
    from home_geometry import HomeGeometry
    from random_path import reference

    scene = None
    try:
        for line in sys.stdin:
            req = json.loads(line)
            try:
                if scene is None:
                    settings = req["settings"]
                    home, _ = reference(settings["home_zip"])
                    scene = HomeGeometry(req["pose"], settings)
                    result = {"home": home}
                else:
                    result = scene.check(req["actual"], req["target"], req["previous"])
                emit(dict(seq=req["seq"], result=result))
            except Exception as exc:
                emit(dict(seq=req["seq"], rejected=str(exc)))
                return
    finally:
        if scene is not None:
            scene.close()


@contextmanager
def geometry(settings, pose):
    if pose is None:
        raise ValueError("큐브 위치가 있는 모드에서만 기하 검사를 시작할 수 있습니다")
    child = ruler.JsonProcess(os.environ["POLICY_PYTHON"], str(Path(__file__).resolve()), "--geometry")
    seq = 0

    def request(timeout, **data):
        nonlocal seq
        seq += 1
        reply = child.request(dict(seq=seq, **data), timeout=timeout)
        if reply.get("seq") != seq:
            raise RuntimeError("HOME 기하 검사 응답 순서 오류")
        if "rejected" in reply:
            raise ValueError(reply["rejected"])
        return reply["result"]

    def check(actual, target, previous=None, *, timeout=PERIOD_S):
        try:
            result = request(timeout, actual=actual, target=target, previous=previous)
        except TimeoutError as exc:
            raise TimeoutError(f"HOME 기하 검사 응답 지연 (남은 시간 {timeout*1000:.1f} ms)") from exc
        floor = result["effective_floor_mm"]
        cube = result["cube_mm"]
        if (not math.isfinite(floor) or floor < 5. - 1e-9
                or floor + settings["height_error_mm"] < cycle.FLOOR_THRESHOLD_MM - 1e-9
                or not math.isfinite(cube) or cube < cycle.CUBE_THRESHOLD_MM):
            raise RuntimeError("작업판 또는 큐브 여유 부족")
        return result

    try:
        home = request(45., settings=settings, pose=pose)["home"]
        yield list(_numbers(home, 6, "HOME")), check
    finally:
        child.close()


def tracker(robot, profile, start, goal):
    return HomeTracker(start, goal, [profile["max_vel_rad_s"][j] for j in JOINTS],
                       [row[-1] for row in robot.joints])


def move(robot, profile, start, goal, check, clearance, record):
    deadline = time.monotonic() + 60.
    state = dict(stage="HOME", phase="arm", joints_rad=start, goal_rad=goal,
                 last_sent_rad=None, sent_count=0)
    try:
        check()
        cycle.direct.validate_start_unchanged(start, ruler.session.fresh_start(robot, deadline))
        actual = list(robot.arm(checked_start=start, deadline=deadline))
        record("armed", joints_rad=actual)
        goal = goal[:5] + [actual[-1]]
        state.update(goal_rad=goal, phase="move")
        control = tracker(robot, profile, actual, goal)
        record("stage", name="HOME", goal_rad=goal, geometry_enabled=clearance is not None)
        fixed_since = None
        due = time.monotonic()
        while True:
            cycle.direct.wait_until(due, deadline)
            limit = min(deadline - cycle.HANDOFF_S, due + PERIOD_S)
            q = list(robot.read(timeout=0.))
            selection = robot.feedback_stamp()
            previous = control.last
            state.update(phase="select", joints_rad=q, feedback_stamp_ns=selection,
                         clearance=None, geometry_ms=None, command_rad=None)
            command = control.step(q, selection)
            state.update(phase="before_publish", command_rad=command)

            def guard(current, stamp):
                # RobotIO reads once more immediately before publishing.
                state.update(joints_rad=list(current), feedback_stamp_ns=stamp)
                if stamp < selection:
                    raise RuntimeError("HOME 피드백 시각 역전")
                check()
                robot.validate_target(current)
                cycle.check_elbow_rise("HOME", current[cycle.ELBOW], actual[cycle.ELBOW],
                                       previous[cycle.ELBOW])
                cycle.near(current, command, TRACKING_LIMIT_RAD, "HOME 추종")
                if abs(current[-1] - goal[-1]) > GRIP_DRIFT_RAD:
                    raise RuntimeError("집게 열림 변화 감지")
                if clearance is not None:
                    started = time.monotonic()
                    remaining = limit - started
                    if remaining <= 0.:
                        raise TimeoutError("HOME 검사 시작 전 명령 기한 초과")
                    state["phase"] = "geometry"
                    try:
                        state["clearance"] = clearance(current, command, previous, timeout=remaining)
                    finally:
                        state["geometry_ms"] = round(1000 * (time.monotonic() - started), 3)
                if robot.feedback_age() > robot.max_age or time.monotonic() >= limit:
                    raise TimeoutError("HOME 전송 전 검사 지연")
                state["phase"] = "publish"

            robot.send(command, before_publish=guard)
            sent = time.monotonic()
            state.update(phase="sent", last_sent_rad=command, sent_count=state["sent_count"]+1)
            if sent >= limit:
                raise TimeoutError("HOME 명령 전송 지연")
            record("sent", stage="HOME", joints_rad=state["joints_rad"], command_rad=command,
                   feedback_stamp_ns=state["feedback_stamp_ns"], clearance=state["clearance"],
                   geometry_ms=state["geometry_ms"], sent_count=state["sent_count"])
            if command == goal:
                if fixed_since is None:
                    fixed_since = sent
                if control.done and sent - fixed_since >= .20:
                    cycle.near(state["joints_rad"], goal, cycle.HOME_TOL, "HOME 정착")
                    break
            due = sent + PERIOD_S

        state["phase"] = "hold"
        check()
        ack = robot.hold_settled(goal, deadline)
        if not cycle.direct.observe_after_hold(robot, goal, deadline, record):
            raise RuntimeError("HOME 정착 후 유지 실패")
        measured = list(ruler.session.fresh_start(robot, deadline))
        state.update(joints_rad=measured, feedback_stamp_ns=robot.feedback_stamp())
        cycle.near(measured, goal, cycle.HOME_TOL, "HOME 유지")
        robot.validate_target(measured)
        if clearance is not None:
            clearance(measured, goal, timeout=min(2., max(0., deadline - time.monotonic())))
        if time.monotonic() >= deadline:
            raise TimeoutError("HOME 유지 확인 기한 초과")
        check()
        robot.finish_settled_hold()
        record("stopped", stage="HOME", joints_rad=measured, hold=ack,
               feedback_stamp_ns=robot.feedback_stamp())
        print("HOME 도착 및 유지 확인. 복귀 스크립트를 종료합니다.")
    except BaseException as exc:
        try:
            robot.stop()
        except Exception as stop_error:
            state["stop_error"] = str(stop_error)
        cycle.log_abort(record, "random_motion_interrupted", exc, **state)
        raise


def run(args, record):
    from home_settings import load

    os.environ["JETSON_CUBE_DRIVER_CONFIG"] = str(pick.CONFIG / "driver.joints.yaml")
    settings, pose, hashes, expected = load(args.height_from, args.cube_from, record)
    if (pose is None) != args.empty_board:
        raise ValueError("작업판 조건 불일치")
    print("실시간 HOME | 저장 HOME 5축, 집게 열림 유지 | SAC·카메라·전체 경로 계산 없음")
    if args.empty_board:
        print("빈 판 관절 추종 | 충돌 검사 프로세스 없음 | 작업판·팔 자체·장애물 충돌 감지 안 됨")
        source = nullcontext((settings["home_rad"], None))
    else:
        print("기록된 큐브 위치 mm", ruler.pair([v * 1000 for v in pose[:2]]))
        source = geometry(settings, pose)
    with source as (home, clearance), RobotIO(
            pick.CONFIG / "robot.v1.json", enable_motion=args.execute) as robot:
        profile = cycle.direct.verify_driver(robot, hashes, expected, record)
        gid = ruler.endpoint(robot)

        def check():
            if ruler.endpoint(robot) != gid:
                raise RuntimeError("드라이버 교체 감지")

        sample = pick.stationary(robot, check)
        start = list(sample["joints_rad"])
        if not ruler.OPEN - cycle.SETTLE_TOLERANCE <= start[-1] <= cycle.APPROACH_OPEN + cycle.TICK:
            raise ValueError(f"열린 빈 집게 필요. 현재 {start[-1]:.6f} rad")
        low, high = ([row[index] for row in robot.joints] for index in (2, 3))
        goal = cycle.reference(home, low, high, "HOME", start[-1])
        robot.validate_target(goal)
        print("출발 실측 rad", [round(v, 6) for v in start])
        print("HOME 목표 rad", [round(v, 6) for v in goal])
        record("home_start", joints_rad=start, goal_rad=goal, driver_gid=gid.hex(), pose=pose,
               geometry_enabled=clearance is not None)
        if clearance is not None:
            try:
                info = clearance(start, start, timeout=2.)
            except ValueError as exc:
                raise ValueError(f"출발 여유 부족 또는 자세 오류. 구동하지 않았습니다. {exc}") from exc
            clearance(goal, goal, timeout=2.)
            first = tracker(robot, profile, start, goal).step(start, robot.feedback_stamp())
            clearance(start, first, start, timeout=2.)
            print(f"출발 집게 높이 추정 {info['effective_floor_mm']:.2f} mm | 이동 중 매 명령 검사")
        if not args.execute:
            print("무구동 확인 완료. 출발·목표 관절값만 확인했습니다." if args.empty_board else
                  "무구동 확인 완료. 출발 자세·첫 명령·목표 자세만 확인했습니다.")
            return
        if profile.get("fix4_settled_hold") is not True:
            raise RuntimeError("HOME 정착 유지 지원 드라이버 필요")
        robot.prepare_settled_hold()
        token = "EMPTY HOME" if args.empty_board else "HOME"
        condition = "판 전체가 비어 있고" if args.empty_board else "큐브가 기록된 위치에 그대로 있고"
        if pick.terminal_prompt(f"{condition} 집게가 비었으며 경로·정지 수단 확인 시 "
                                f"{token} 입력, Enter 취소 > ", record, expected=token) != token:
            return
        check()
        live = list(ruler.session.fresh_start(robot, time.monotonic()+1.))
        cycle.direct.validate_start_unchanged(start, live)
        robot.validate_target(live)
        if clearance is not None:
            clearance(live, live, timeout=2.)
        record("home_approved", empty_board=args.empty_board)
        print("HOME 실시간 추종 시작", flush=True)
        move(robot, profile, live, goal, check, clearance, record)


def main():
    if sys.argv[1:] == ["--geometry"]:
        return geometry_server()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--check-live", action="store_true")
    board = parser.add_mutually_exclusive_group(required=True)
    board.add_argument("--cube-from", type=Path, help="현재 큐브가 그대로 있는 회차 폴더")
    board.add_argument("--empty-board", action="store_true", help="빈 판·빈 집게 전용. 충돌 검사 없이 관절 추종")
    parser.add_argument("--height-from", type=Path, help="기본값은 HOME 복귀가 기록된 최근 높이 측정")
    args = parser.parse_args()
    if (args.cube_from and not os.environ.get("POLICY_PYTHON")) or (args.execute and not sys.stdin.isatty()):
        parser.error("jetson.sh driver-python 필요. 구동은 대화형 터미널에서만 가능합니다")
    import fcntl
    pick.LOGS.mkdir(exist_ok=True)
    with (pick.LOGS / ".trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = Path(tempfile.mkdtemp(prefix="random_loop_", dir=pick.LOGS))
        print("HOME 로그", folder, flush=True)
        with (folder / "events.jsonl").open("a", encoding="utf8") as stream:
            record = ruler.TrialJournal(stream)
            try:
                run(args, record)
            except BaseException as exc:
                cycle.log_abort(record, "aborted", exc)
                raise
            finally:
                if args.execute:
                    print("자동 재시도 없음. 토크가 유지될 수 있습니다. 현장에서 정지를 확인하세요.")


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
    except Exception as error:
        sys.exit(f"실시간 HOME 중단: {error}")
