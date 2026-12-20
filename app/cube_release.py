"""Recover an interrupted CARRY with a supported cube. No pick or replay."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import tempfile

import pick_cycle as pick
import pick_motion as motion
import pose_cycle as cycle
import release_motion
import release_record
import ruler
from robot_io import RobotIO, _numbers


APP = Path(__file__).resolve().parent
PROTOCOL = "supported_release_v1"
# The previous destination-only revision stored the same grasp transform.
PRE_BOARD = dict(
    pick_cycle="741c38d23eab9a66ddc56f57ad369fb9f786870352d3bb4729d244110e2fbd06",
    pick_carry="3f5609761e0365f7ce889479ef182898cdaaa193e1d4bf9dfbc9f68defd4413c",
)


def interrupted_carry(source, events, identity):
    """Only the last sent CARRY endpoint is recoverable. Never replay it."""
    old = dict(identity, hashes=dict(identity["hashes"], **PRE_BOARD))
    if (source["identity"] not in (identity, old) or source["status"] != "carrying"
            or source["settings"]["survey"] is not False or not source.get("driver_gid")
            or source.get("grip_confirmed") is not True or source.get("carry_started") is not True
            or "destination_command" in source or "placed" in source or "released" in source):
        raise ValueError("같은 장비에서 파지 확인 후 CARRY 중단된 회차만 복구 가능")
    stage = sent = stop = aborted = None
    for event in events:
        kind = event["event"]
        if kind in ("armed", "stage", "arrived", "stopped", "manual_rearmed"):
            stage = event.get("name") if kind == "stage" else None
            sent = stop = aborted = None
        elif kind == "sent":
            sent, stop, aborted = event, None, None
        elif kind == "pick_interrupted":
            stop, aborted = event, None
        elif kind == "aborted":
            aborted = event
    if (stage != "CARRY" or not stop or not sent or not aborted
            or stop["stage"] != stage or sent["stage"] != stage or stop["phase"] != "sent"
            or not stop["reason"].startswith("CARRY 정착 실패") or "stop_error" in stop
            or aborted["reason"] != stop["reason"] or stop["dwell_left"] != 1
            or stop["progress"] != stop["total_steps"] or stop["progress"] <= 0
            or sent["command_rad"] != stop["last_sent_rad"]
            or sent["feedback_stamp_ns"] != stop["feedback_stamp_ns"]):
        raise ValueError("운반 끝점 정착 중단과 최종 정지 기록 불일치")
    anchor = list(_numbers(stop["joints_rad"], 6, "CARRY stop"))
    command = _numbers(sent["command_rad"], 6, "CARRY command")
    field = source["payload"]["held_data"]["field_grip"]
    motion.check_load(field, anchor[-1], command[-1])
    cycle.near(anchor[:5], command[:5], motion.HOLD_AT, "운반 중단 오차", names=cycle.JOINTS[:5])
    return anchor, stop["feedback_stamp_ns"]


def check_anchor(q, anchor, field, *, settled=None):
    # CARRY feedback is captured before stop() requests a measured-position hold.
    if settled is not None:
        cycle.direct.validate_start_unchanged(settled, q)
    for j, (a, b) in enumerate(zip(q, anchor, strict=True)):
        if settled is not None and j == motion.SHOULDER:
            # The independent post-stop shoulder reading already passed the
            # original CARRY gate. The fresh 0.005 rad check above is stricter.
            continue
        tolerance = cycle.SETTLE_TOLERANCE if j in (motion.SHOULDER, cycle.ELBOW) else motion.HOLD_DRIFT
        if abs(a-b) > tolerance:
            raise ValueError(f"중단 기록 이후 {cycle.JOINTS[j]} 변위 초과. "
                             f"기록 {b:.6f}, 실측 {a:.6f}, 편차 {a-b:+.6f} rad, 한계 {tolerance:g} rad. 복구 금지")
    motion.check_load(field, q[-1], field["command_rad"])


def post_stop_sample(events, rig, anchor, stamp, field):
    """Accept one later, unpowered HOME check that stopped at the jaw gate."""
    if [e["event"] for e in events] != ["initial_configuration", "driver_profile", "cycle_start", "aborted"]:
        raise ValueError("구동 이력이 없는 HOME 출발 검사 기록 한 건이 필요합니다")
    configuration, driver, sample, abort = events
    if (configuration["identity"] != rig or driver["profile"]["sha256"] != rig["hashes"]["driver.joints.yaml"]
            or sample.get("motor_output") is not False
            or not abort["reason"].startswith("START: 집게 ") or "HOME" not in abort["reason"]
            or type(sample["feedback_stamp_ns"]) is not int or sample["feedback_stamp_ns"] <= stamp):
        raise ValueError("운반 중단 이후 같은 장비에서 집게각으로 차단된 HOME 검사 기록이 필요합니다")
    q = list(_numbers(sample["joints_rad"], 6, "post-stop feedback"))
    check_anchor(q, anchor, field)
    if q[-1] >= cycle.RELEASED_RAD:
        raise ValueError("정지 기록의 닫힌 집게 상태 불일치")
    return q, sample["feedback_stamp_ns"]


def home_plan(engine, start, home, obstacle):
    """Keep the existing HOME controller, including its trim and travel limits."""
    import numpy as np
    import release_retreat

    cycle.check_start(start, engine.low, engine.high, departure_home=None)
    if abs(start[-1]-.55) > motion.HOLD_DRIFT:
        raise ValueError("수직 후퇴 후 집게 열림 불일치")
    goal = cycle.reference(home, engine.low, engine.high, "HOME", cycle.opening_goal(start, True))
    rows = cycle.segment(np.asarray(start), goal, engine.speeds, True, cycle.HOME_BIAS)
    rows = np.vstack((rows, np.tile(rows[-1], (cycle.dwell_ticks("HOME"), 1))))
    legs = [dict(name="HOME", goal=goal, commands=rows.tolist())]
    screen = release_retreat.screen_home(engine, start, legs, **obstacle)
    return dict(start=start, origin=start, home=home, low=engine.low.tolist(),
                high=engine.high.tolist(), legs=legs, screen=screen, duration_s=len(rows)*motion.DT,
                summary=dict(screen, physics=False, duration_s=len(rows)*motion.DT))


def prepare(engine, request):
    """Policy process only. No ROS, torque, vision or dynamics replay."""
    import numpy as np
    from direct_plan import first_issue
    import release_open
    import release_retreat

    op, q = request["op"], request["start"]
    if op == "stopped_height":
        from direct_plan import MIN_BOARD_M
        tip = pick.teach.geometry(engine.runner.env, q)["tip_mm"]
        return dict(model_tip_mm=tip, effective_floor_mm=tip-request["height_error_mm"],
                    minimum_mm=1000*MIN_BOARD_M)
    if op == "release":
        return release_open.plan(engine, q, request["held_data"],
                                 height_error_mm=request["height_error_mm"],
                                 confirmed_supported=request["confirmed_supported"])
    if op == "resume_retreat":
        # A stopped open hand has a new measured origin. Never reuse the
        # pre-opening path, old hold setpoint or the original pick target.
        result = release_retreat.plan(engine, q, **request["obstacle"],
                                      start_command=q, resume_open=True)
    elif op == "retreat":
        candidate = request.get("prepared")
        if candidate and candidate["start"][:5] == q[:5]:
            # The five joints did not move. Only the encoder-to-hold opening
            # interval is new. The full retreat was screened before RELEASE.
            release_retreat.check_open_pose(engine, q, **request["obstacle"])
            result = dict(candidate, start=q)
        else:
            result = release_retreat.plan(engine, q, **request["obstacle"],
                                          start_command=[*q[:5], .55])
    elif op == "home":
        from make_route import captured_joints
        mapping = json.loads((pick.CONFIG/"robot.v1.json").read_bytes())
        home, _ = captured_joints(Path(request["home_zip"]), mapping)
        result = home_plan(engine, q, home, request["obstacle"])
    else:
        raise ValueError("지원하지 않는 복구 구간")
    rows = np.asarray(result["legs"][0]["commands"])
    issue = first_issue(np.arange(1, len(rows)+1)*motion.DT, rows, np.asarray(q),
                        engine.low, engine.high, engine.steps, 30, engine.speeds)
    if issue:
        raise ValueError(f"복구 드라이버 추종 사전 검사 {issue}")
    return result


def serve():
    from direct_plan import APP as policy_app, PolicyRunner
    from policy_runner import emit
    runner = PolicyRunner(policy_app/"motion_001")
    try:
        engine = ruler.Engine(runner)
        emit(dict(protocol=PROTOCOL, pid=os.getpid()))
        for line in sys.stdin:
            request = json.loads(line)
            try:
                emit(dict(seq=request["seq"], result=prepare(engine, request)))
            except (ValueError, RuntimeError) as exc:
                emit(dict(seq=request["seq"], rejected=str(exc)))
    finally:
        runner.env.close()


class Planner(ruler.Planner):
    def __enter__(self):
        self.child = ruler.JsonProcess(self.interpreter, str(Path(__file__).resolve()), "--planner")
        try:
            if self.child.receive(90.) != dict(protocol=PROTOCOL, pid=self.child.proc.pid):
                raise RuntimeError("복구 계획기 응답 불일치")
            return self
        except BaseException:
            self.child.close()
            raise


def obstacle_for(opening, survey_mm):
    return dict(stationary_cube_center=opening["stationary_cube_center"],
                stationary_cube_quat=opening["stationary_cube_quat"],
                height_error_mm=max(survey_mm, opening["height_error_mm"]))


def verify_open_stop(opened, live, last, obstacle, planner, record):
    """Diagnose a failed handoff only after RELEASE has stopped. Never retry it."""
    try:
        release_motion.require_open(opened, live, last)
    except ValueError as exc:
        details = dict(joints_rad=opened, hold_rad=last, reason=str(exc),
                       arm_delta_rad=[a-b for a,b in zip(opened[:5], live[:5], strict=True)],
                       height_error_mm=obstacle["height_error_mm"], retreat_started=False)
        print(f"RELEASE 정지. 실측 집게 {opened[-1]:.6f} rad. 후퇴·HOME 미실행.", flush=True)
        try:
            height = planner.request(op="stopped_height", start=list(opened),
                                     height_error_mm=obstacle["height_error_mm"])
            details.update(height)
            print(f"열기 후 실측각 기준 판 여유 추정 {height['effective_floor_mm']:.2f} mm "
                  f"(최소 {height['minimum_mm']:.2f} mm). 실측 높이가 아닙니다.")
        except (ValueError, RuntimeError, OSError, KeyError) as diagnostic:
            details["height_unavailable"] = str(diagnostic)
        record("open_stop_rejected", **details)
        raise


def retreat_then_home(retreat, obstacle, settings, planner, robot, profile, check, record, *, resume_open=False):
    record("plan", operation="retreat", plan=retreat)
    stopped = release_motion.withdraw(robot, retreat, check, record, resume_open=resume_open)
    current = pick.stationary(robot, check)["joints_rad"]
    cycle.direct.validate_start_unchanged(stopped, current)
    print("수직 후퇴 정착 확인. 집게 열림 유지. HOME 경로 계산 중.", flush=True)
    home = planner.request(op="home", start=current, obstacle=obstacle, home_zip=settings["home_zip"])
    cycle.validate(home, current, robot, profile, to_home=True)
    pick.show(home)
    record("plan", operation="home", plan=home)
    if pick.terminal_prompt("큐브가 판에 남고 집게·경로가 비었으면 HOME 입력, Enter 정지 유지 > ",
                            record, expected="HOME") != "HOME":
        record("cancelled", stage="HOME")
        return
    cycle.follow(robot, home, check, record)


def resume_retreat(args, src, rig, gid, settings, planner, robot, profile, check, record):
    """After a finished RELEASE, obtain permission only for a newly planned withdrawal."""
    log = args.resume_retreat.resolve()
    claim = src.with_name("retreat_started.json")
    if claim.exists():
        raise ValueError("이 회차에서 이미 후퇴를 시작했습니다. 중복 실행 금지")
    stopped, stamp, obstacle = release_record.load_resume(src, log, rig, gid, settings["height_error_mm"])

    def measure():
        q = pick.stationary(robot, check)["joints_rad"]
        record("retreat_feedback", source=str(log), measured_rad=q, stopped_rad=stopped,
               feedback_stamp_ns=robot.feedback_stamp(), driver_gid=gid.hex(), motor_output=False)
        if robot.feedback_stamp() <= stamp:
            raise ValueError("열림 정지 이후 피드백이 필요합니다")
        cycle.direct.validate_start_unchanged(stopped, q)
        if not .55-motion.HOLD_DRIFT <= q[-1] <= .55+cycle.TICK:
            raise ValueError("집게 열림 유지 확인 실패. 후퇴 금지")
        return q

    def build(q):
        check()
        height = planner.request(op="stopped_height", start=q, height_error_mm=obstacle["height_error_mm"])
        record("retreat_start_height", **height)
        print("현재 실측 6축 rad", [round(x, 6) for x in q])
        print(f"작업판 여유 추정 {height['effective_floor_mm']:.2f} mm | 최소 {height['minimum_mm']:.2f} mm")
        if not height["effective_floor_mm"] >= height["minimum_mm"]:
            raise ValueError("후퇴 출발점 작업판 여유 부족. 모터 명령 없음")
        plan = planner.request(op="resume_retreat", start=q, obstacle=obstacle)
        release_motion.validate(plan, q, robot, profile, resume_open=True)
        pick.show(plan)
        print(f"현재 집게 {q[-1]:.6f} rad 고정 | 후퇴 {plan['rise_mm']:.1f} mm | "
              f"초기 패드 분리 {plan['outward_mm']:.1f} mm")
        return plan

    print("열기 완료 기록 확인. 집게 재개방 없이 현재 자세에서 후퇴만 계획합니다.", flush=True)
    q = measure()
    retreat = build(q)
    if not args.execute:
        record("retreat_checked", motor_output=False)
        print("후퇴 무구동 검사 통과. HOME은 실제 후퇴 완료 후 계획합니다.")
        return
    token = pick.terminal_prompt(
        "전원·토크 유지, 큐브가 그대로 판 위에 있고 양 패드와 분리, 경로·정지 수단 확인 시 RETREAT 입력, Enter 취소 > ",
        record, expected="RETREAT")
    if token != "RETREAT":
        record("cancelled", stage="RETREAT")
        return
    live = measure()
    cycle.direct.validate_start_unchanged(q, live)
    if live != q:
        retreat = build(live)
    check()
    with claim.open("x", encoding="utf8") as receipt:
        json.dump(dict(source=str(log), log=record.stream.name), receipt)
    retreat_then_home(retreat, obstacle, settings, planner, robot, profile, check, record, resume_open=True)


def recover(args, planner, record):
    src = pick.session_path(args.source)
    source = pick.load_session(args.source)
    settings = source["settings"]
    claim = src.with_name("release_started.json")
    if args.resume_retreat is None and claim.exists():
        raise ValueError("이미 열기 시작한 회차입니다. 같은 명령 재실행 금지")
    if args.resume_retreat is not None and not claim.is_file():
        raise ValueError("집게 열기 실행 기록이 없는 회차입니다")
    signatures, hashes, expected, identity = ruler.preflight(record)
    rig = dict(identity, hashes=identity["hashes"].copy())
    for key in ("home_zip", "ready_zip"):
        path = Path(settings[key]).resolve()
        if not path.is_relative_to((pick.LOGS/"poses").resolve()):
            raise ValueError("해당 설치의 자세 기록 필요")
        signatures[path] = ruler.signature(path)
        identity["hashes"][key] = cycle.direct.digest(path)
    for name in ("pick_cycle", "pick_motion", "pick_path", "pick_clearance", "pick_carry", "pose_cycle"):
        script = APP/(name+".py")
        signatures[script] = ruler.signature(script)
        identity["hashes"][name] = cycle.direct.digest(script)
    log = src.with_name("events.jsonl")
    for path in (src, log, *(APP/(name+".py") for name in
                            ("cube_release", "release_open", "release_retreat", "release_motion", "release_record"))):
        signatures[path] = ruler.signature(path)
    if args.resume_retreat is not None:
        for path in (claim, args.resume_retreat.resolve()):
            signatures[path] = ruler.signature(path)
    with log.open("rb") as events:
        anchor, stamp = interrupted_carry(source, (json.loads(s) for s in events), identity)
    held = source["payload"]["held_data"]
    settled = None
    if args.settled_log is not None:
        reference = args.settled_log.resolve()
        if reference.parent != pick.LOGS.resolve() or not reference.match("pose_cycle_*.jsonl"):
            raise ValueError("이 설치의 logs/pose_cycle_*.jsonl 파일이 필요합니다")
        signatures[reference] = ruler.signature(reference)
        with reference.open("rb") as stream:
            settled, stamp = post_stop_sample([json.loads(line) for line in stream],
                                              rig, anchor, stamp, held["field_grip"])
        record("post_stop_reference", path=str(reference), joints_rad=settled,
               feedback_stamp_ns=stamp, carry_rad=anchor)
        print(f"어깨 기준 rad | CARRY {anchor[1]:.6f} | 정지 후 {settled[1]:.6f}")
    survey_mm = settings["height_error_mm"]
    with RobotIO(pick.CONFIG/"robot.v1.json", enable_motion=args.execute) as robot:
        profile = cycle.direct.verify_driver(robot, hashes, expected, record)
        gid = ruler.endpoint(robot)
        if source["driver_gid"] != gid.hex() or profile.get("fix4_settled_hold") is not True:
            raise ValueError("운반 이후 드라이버 교체 또는 정착 유지 미지원")
        if args.execute:
            robot.prepare_settled_hold()
        if ruler.measure_feedback(robot, 2.)["maximum_interval_s"] > robot.max_age:
            raise RuntimeError("관절 피드백 간격 초과")

        def check():
            planner.check()
            if ruler.endpoint(robot) != gid:
                raise RuntimeError("드라이버 교체 감지")
            for file, signature in signatures.items():
                if ruler.signature(file) != signature:
                    raise RuntimeError(f"복구 중 파일 변경 {file.name}")

        if args.resume_retreat is not None:
            return resume_retreat(args, src, rig, gid, settings, planner, robot, profile, check, record)

        def measure(stage):
            sample = pick.stationary(robot, check)
            current = sample["joints_rad"]
            record("recovery_feedback", stage=stage, joints_rad=current,
                   carry_rad=anchor, delta_rad=[a-b for a,b in zip(current, anchor, strict=True)],
                   span_rad=sample["span_rad"], feedback_stamp_ns=robot.feedback_stamp(),
                   driver_gid=gid.hex(), motor_output=False)
            return current

        q = measure("before_approval")
        if robot.feedback_stamp() <= stamp:
            raise ValueError("중단 후 새 피드백 확인 실패")
        check_anchor(q, anchor, held["field_grip"], settled=settled)
        record("recovery_start", source=str(src.parent), joints_rad=q, driver_gid=gid.hex())
        print("복구 출발 실측 rad", [round(x, 6) for x in q])
        print("팔 5축 명령 고정, 집게만 0.55 rad까지 열고 열림 확인 직후 자동 수직 후퇴.")
        print("큐브 지지·미끄러짐을 감지하지 못합니다. 걸림·기울어짐·지지 불확실 시 취소하세요.")
        if not args.execute:
            print("회차·드라이버·정지각 일치. 무구동 확인 종료. 경로는 지지 확인 후 계산합니다.")
            return
        token = pick.terminal_prompt(
            "큐브가 판에 안정적으로 지지되고 열림·후퇴 공간과 정지 수단 확인 시 RELEASE 입력, Enter 취소 > ",
            record, expected="RELEASE")
        if token != "RELEASE":
            record("cancelled", stage="RELEASE")
            return
        live = measure("after_approval")
        cycle.direct.validate_start_unchanged(q, live)
        check_anchor(live, anchor, held["field_grip"], settled=settled)
        record("support_confirmed", joints_rad=live)
        print("열기와 자동 후퇴 경로 계산 중. 아직 구동하지 않습니다.", flush=True)
        opening = planner.request(op="release", start=live, held_data=held,
                                  height_error_mm=survey_mm, confirmed_supported=True)
        motion.validate(opening, "release", live, robot, profile)
        if opening["origin"] != live:
            raise ValueError("열기 전 팔 유지 명령 불일치")
        obstacle = obstacle_for(opening, survey_mm)
        open_goal = opening["legs"][0]["goal"]
        prepared = planner.request(op="retreat", start=open_goal, obstacle=obstacle)
        release_motion.validate(prepared, open_goal, robot, profile)
        print(f"기존 높이차 {survey_mm:.2f} mm, 지지 확인 위치의 모델 추정 {opening['height_error_mm']:.2f} mm")
        pick.show(opening)
        print(f"열림 확인 후 자동 후퇴 {prepared['rise_mm']:.1f} mm, 초기 패드 분리 {prepared['outward_mm']:.1f} mm")
        record("plan", operation="release", plan=opening)
        check()
        with claim.open("x", encoding="utf8") as receipt:
            json.dump(dict(log=record.stream.name), receipt)
        opened, last = motion.run(robot, opening, check, record)
        verify_open_stop(opened, live, last, obstacle, planner, record)
        print("집게 열림 확인. 실측 기준 자동 수직 후퇴 준비.", flush=True)
        retreat = planner.request(op="retreat", start=list(opened), obstacle=obstacle, prepared=prepared)
        release_motion.validate(retreat, opened, robot, profile)
        pick.show(retreat)
        print(f"수직 후퇴 {retreat['rise_mm']:.1f} mm, 초기 패드 분리 {retreat['outward_mm']:.1f} mm", flush=True)
        retreat_then_home(retreat, obstacle, settings, planner, robot, profile, check, record)


def main():
    if sys.argv[1:] == ["--planner"]:
        return serve()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--from", type=Path, dest="source", required=True, help="중단된 logs/pick_... 폴더")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--settled-log", type=Path, help="중단 후 무구동 HOME 집게각 검사 로그")
    reference.add_argument("--resume-retreat", type=Path, help="열기 완료 직후 중단된 cube_release_*.jsonl로 후퇴만 재개")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--check-live", action="store_true", help="무구동 검사. 후퇴 재개 시에는 새 경로까지 확인")
    args = parser.parse_args()
    if not os.environ.get("POLICY_PYTHON") or not sys.stdin.isatty():
        parser.error("driver-python 대화형 터미널 필요")
    import fcntl
    os.environ["JETSON_CUBE_DRIVER_CONFIG"] = str(pick.CONFIG/"driver.joints.yaml")
    with (pick.LOGS/".trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", prefix="cube_release_",
                                         suffix=".jsonl", dir=pick.LOGS, delete=False) as stream:
            print("복구 로그", stream.name, flush=True)
            record = ruler.TrialJournal(stream)
            try:
                with Planner(os.environ["POLICY_PYTHON"]) as planner:
                    recover(args, planner, record)
            except BaseException as exc:
                cycle.log_abort(record, "aborted", exc)
                raise
            finally:
                print("세션 종료. 토크가 유지될 수 있습니다. 실제 정지 상태를 확인하세요.")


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
        sys.exit(f"복구 중단: {exc}")
