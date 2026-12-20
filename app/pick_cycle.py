"""Opt-in continuous pick. Policy geometry runs in a separate, unarmed process."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import time

import grasp_teach as teach
import pick_carry
import pick_motion as motion
import pose_cycle as cycle
import ruler
from robot_io import RobotIO, _numbers

BOARD = [280., 0.]
DESTINATION_BOARD_MM = (390., 0.)
CONFIG = cycle.CONFIG
LOGS = cycle.ROOT/"logs"
SCHEMA = "fixed_pick_v1"
# This revision recorded the pose before rejecting the measurement. Only its
# stationary survey may be remeasured, never its motion plan or approved grasp.
PRE_RETRY_VERSION = "53378d54d79113c464d102972f65d3b057e0aa73cec2483fad8d4fb4b7c8e427"
PRE_TTY_VERSION = "b725874571e4c4ddc84329e5dcd5f73513aa78073f81cceb735016ed4c9cadfc"
PRE_EMPTY_HOME_VERSION = "8cc3b35da3034a2b010d0314638e453dc3a3d6235d495c9e1e35842a796e88e9"
LEGACY_CARRY = "376213b1038056e120c4cfb18ec7b98d24754f2b8a6f07e4dd3e1fe0b8d93ea3"
# The previous release uses the same survey geometry, calibration and HOME.
# Its height measurements are reusable, never its motor plans.
PRE_PACING = dict(
    pick_carry=LEGACY_CARRY,
    pick_cycle="70d230c9d178b810912730e54d1647bf47b70d20ab5e42b0f430a561e2b25d16",
    pick_motion="601c27057a28ff05401ce891035ce19787f17db335e8ca15dd18c08c774c267d",
    pick_clearance="25327a2dd613abfcbf9d8fb5ecad646b97980fadd3692be255994e445bd3c500",
)
PRE_DIRECT = dict(
    pick_carry=LEGACY_CARRY,
    pick_cycle="dbc088600ccd080d0bdf71147f3a0ed2887c2824f4a63932cf262eb52313d6ef",
    pick_motion="2161cea57474ed98b5e1b173b0888f133cdba46c0ba043e5e3a648f9f58bcee9",
    pick_clearance="c59198c5a636ed9681c9a146bdc871d6a62af981629a05cadd8f9b9dac7d8bbf",
)
PRE_HELD = dict(
    pick_carry=LEGACY_CARRY,
    pick_cycle="a4ff27ed7b13392ce427d6d89fe5b8a9120833f5115b8d6c16c6717871693c3d",
    pick_motion="6586707bbc1eb3378e5d3962b9a2385bd234967bd2b129681ce0ece753304400",
    pick_clearance="31a80be96d54430b23fb88062b787eccfa9a75b0bf6e063afaa6634a121ae00d",
)
PRE_AIRBORNE = dict(
    pick_cycle="418b1cc6e3a8b517c212b4248d70d696cf71f881a21a49b251c5cc85fc531ebf",
    pick_motion="af6a76861db333422f73efd708012eafc48b4f5d314789268d0222bc39c5827d",
    pick_carry="43c20528893a83ca2683128412f12653cfc101de40e268e1913b34a8b7a7d59f",
    pick_clearance="2c38125febdf82f2bde6d2798ae4ca85b57b7b097169ae46fd1ae2a4edc0ef66",
)
PRE_BOARD_TARGET = dict(
    pick_cycle="741c38d23eab9a66ddc56f57ad369fb9f786870352d3bb4729d244110e2fbd06",
    pick_carry="3f5609761e0365f7ce889479ef182898cdaaa193e1d4bf9dfbc9f68defd4413c",
)
# The full-board hooks are opt-in for random PREGRASP. Survey geometry did not
# change. Limit this compatibility to completed height records, never commands.
PRE_RANDOM_BOARD = dict(
    pick_cycle="52d10f1dbc560a195444706adb5bf9c173c6acf2cb276e647caf4574c2ee83de",
    pick_path="b695a4cffdaae3b1b97fbafaada1c30e1fe7c510789306bf06f017720d30a1b3",
    pick_clearance="bf1fda8750cde6d8f7f02f80b40d58966d6ab67b61f8d89c9cbc4e1863aa4600",
)
MIN_CLOSE_RAD = .02


def destination_matches(settings, model_mm):
    board = settings.get("destination_board_mm")
    expected = [390., 0.] if board is None else pick_carry.board_target_mm(board)
    actual = _numbers(model_mm, 2, "destination model XY mm")
    return math.dist(expected, actual) <= 1e-6


def closure(engine, actual, origin, cube, error, confirmed=None):
    """Find a model-width stop, never a full-close or force command."""
    import numpy as np
    import pick_clearance as clearance
    scene = clearance.Scene(engine, cube, height_error_mm=error)
    env = engine.runner.env
    def width(jaw):
        scene.forward([*actual[:5], jaw])
        d = scene.data
        return float((d.site_xpos[env.moving_pad_site_id]-d.site_xpos[env.fixed_pad_site_id])
                     @ scene.tool()[1][:, 0])
    low, high = max(0., engine.low[-1]), actual[-1]
    # Hard search bound only. limit_close must stop at the first admissible
    # opposing contacts, or before an invalid contact, whichever comes first.
    diameter = 2*env.cube_half_size-.0005
    if not width(low) < diameter < width(high):
        raise ValueError("25 mm 큐브 폭에 맞는 집게 각도 없음")
    for _ in range(16):
        mid = (low+high)/2
        if width(mid) > diameter:
            high = mid
        else:
            low = mid
    endpoint = max(math.ceil(high/cycle.TICK)*cycle.TICK, motion.LOADED_COMMAND)
    if confirmed is not None:
        # A recorded, operator-confirmed stop may shorten the ramp only.
        if not math.isfinite(confirmed) or not 0. < confirmed < actual[-1]-MIN_CLOSE_RAD:
            raise ValueError("기록된 집게 각도 범위 오류")
        endpoint = max(endpoint, math.ceil(confirmed/cycle.TICK-1e-9)*cycle.TICK)
    changeover = max(endpoint, motion.GRASP_RAD+motion.FREE_BUFFER)
    count = math.ceil((origin[-1]-changeover)/motion.JAW_STEP)
    if not 0 < count < 250:
        raise ValueError("닫기 범위 초과")
    approach = np.linspace(origin[-1], changeover, count+1)[1:]
    final = np.linspace(changeover, endpoint, math.ceil((changeover-endpoint)/cycle.TICK)+1)[1:]
    rows = [[*origin[:5], float(q)] for q in np.r_[approach, final]]
    dwell = motion.DWELL["CLOSE"]
    leg = dict(name="CLOSE", measured_start=actual, goal=[*actual[:5], endpoint],
               commands=rows+[rows[-1]]*dwell)
    leg, screen = clearance.limit_close(engine, origin, leg, cube, height_error_mm=error,
                                        dwell=dwell, with_screen=True)
    motion.compact_free_stroke(leg, screen, origin)
    return dict(legs=[leg], screen=screen, duration_s=len(leg["commands"])*motion.DT,
                modeled_width_mm=width(leg["goal"][-1])*1000)


def prepare(engine, request):
    """Used by the policy process and offline review. No ROS client here."""
    import numpy as np
    import direct_plan as dp
    import pick_clearance as clearance
    import pick_path
    from make_route import captured_joints

    op, settings = request["op"], request["settings"]
    error = settings["height_error_mm"]
    empty = settings["survey"]
    if not 0 <= error <= 25 or abs(settings["z_mm"]) > 5 or (empty and op not in ("approach", "pose", "home")):
        raise ValueError("빈 판 또는 높이 설정 불일치")
    cube, target = map(np.asarray, ruler.coordinates(BOARD, settings["offset_mm"]))
    actual = request.get("start")
    if op == "pose":
        return teach.geometry(engine.runner.env, actual)
    if op == "approach":
        mapping = json.loads((CONFIG/"robot.v1.json").read_bytes())
        home, hid = captured_joints(Path(settings["home_zip"]), mapping)
        ready, rid = captured_joints(Path(settings["ready_zip"]), mapping)
        if hid == rid:
            raise ValueError("별도 HOME 및 READY 기록 필요")
        actual = home if actual is None else actual
        def check(candidate):
            candidate["screen"] = clearance.screen(engine, actual, candidate["legs"], cube,
                                                   height_error_mm=error, empty=empty)
            if empty and candidate["screen"]["floor_mm"] < ruler.align.FLOOR_THRESHOLD_MM:
                raise ValueError("높이 측정용 빈 판 경로 여유 부족")
        plan = pick_path.approach(engine, actual, ready, home, cube, target, settings["z_mm"],
                                  height_error_mm=25. if empty else error, check=check)
        plan.update(home=home, ready=ready)
        origin = actual
    elif (op == "home" and empty) or (op == "empty_home" and not empty):
        # Empty-board survey or explicitly confirmed, unloaded post-pick recovery.
        mapping = json.loads((CONFIG/"robot.v1.json").read_bytes())
        home, _ = captured_joints(Path(settings["home_zip"]), mapping)
        cycle.check_start(actual, engine.low, engine.high, departure_home=None)
        if abs(actual[-1]-.55) > cycle.SETTLE_TOLERANCE:
            raise ValueError("빈 판 복귀 전 집게 열림 미확인")
        goal = cycle.reference(home, engine.low, engine.high, "HOME", max(actual[-1], .55))
        rows = cycle.segment(np.asarray(actual), goal, engine.speeds, True, cycle.HOME_BIAS)
        rows = np.vstack((rows, np.tile(rows[-1], (cycle.dwell_ticks("HOME"), 1))))
        legs = [dict(name="HOME", goal=goal, commands=rows.tolist())]
        plan = dict(legs=legs, home=home, duration_s=len(rows)*motion.DT,
                    screen=clearance.screen(engine, actual, legs, cube, empty=True, height_error_mm=error))
        origin = actual
    elif op == "close":
        # RobotIO rearms at the encoders. Preserve the five held arm
        # setpoints (including elbow trim), never reopen toward the old .55.
        origin = [*request["origin"][:5], actual[-1]]
        clearance.measure(engine, actual, cube, height_error_mm=error)
        plan = closure(engine, actual, origin, cube, error, (request.get("payload") or {}).get("confirmed_rad"))
    elif op == "grip":
        return clearance.grasp_cube(engine, actual, cube, height_error_mm=error)
    elif op == "airborne":
        source = request["payload"]
        origin = request["origin"]
        held = source["held_data"]
        if actual != origin or "airborne_anchor_rad" not in held["field_grip"]:
            raise ValueError("공중 정지 자세와 운반 시작값 불일치")
        plan = pick_carry.resume_carry(engine, actual, held, source["destination_model_mm"],
                                       height_error_mm=error, start_command=origin,
                                       destination_mm=settings.get("destination_board_mm"))
        plan["screen"] = clearance.screen(engine, actual, plan["legs"], held["cube"], held=True,
                                          height_error_mm=error, field_grip=held["field_grip"],
                                          airborne=held)
    elif op == "carry":
        origin = request.get("origin") or actual
        field = None
        if (request.get("payload") or {}).get("field_candidate"):
            if not motion.contact_candidate(actual[-1], origin[-1]):
                raise ValueError("실측 파지각과 유지 명령 불일치")
            held, field = clearance.field_grasp(engine, actual, cube, height_error_mm=error,
                                                command_rad=origin[-1])
        else:
            held = clearance.grasp_cube(engine, actual, cube, height_error_mm=error)
        plan = pick_carry.plan(engine, actual, held, destination_mm=settings.get("destination_board_mm"),
                               height_error_mm=error, start_command=origin,
                               field_grip=field)
        if field is not None:
            plan["field_grip"] = plan["held_data"]["field_grip"] = field
            plan["legs"][0]["shoulder_trim_rad"] = motion.TRIM_TICKS*cycle.TICK
            plan["legs"][1]["trim_unwind_rows"] = motion.UNWIND_ROWS
        plan["legs"][0]["start_command"] = origin
        plan["estimated_cube_pose"] = held
        plan["screen"] = clearance.screen(engine, actual, plan["legs"], held, held=True,
                                           height_error_mm=error, field_grip=field)
    elif op in ("bottom", "place", "release"):
        source = request["payload"]
        held = source["held_data"]
        target_mm = source["destination_model_mm"]
        if not destination_matches(settings, target_mm):
            raise ValueError("운반 회차의 작업판 도착점과 하강 목표 불일치")
        if op == "bottom":
            return pick_carry.bottom_mm(engine, actual, held["center"], held["rotation"])
        origin = request["origin"]
        error = source["destination_height_error_mm"]
        field = held.get("field_grip")
        if field is not None:
            motion.check_load(field, actual[-1], origin[-1])
        if op == "place":
            plan = pick_carry.placement(engine, actual, held["center"], target_mm,
                                        height_error_mm=error, attachment_rotation=held["rotation"],
                                        start_command=origin, field_grip=field)
        else:
            count = math.ceil((.55-origin[-1])/motion.JAW_STEP)
            if not 0 < count < 250:
                raise ValueError("목표점에서 열기 범위 초과")
            rows = [[*origin[:5], float(j)] for j in np.linspace(origin[-1], .55, count+1)[1:]]
            rows.extend([rows[-1]]*motion.DWELL["RELEASE"])
            plan = dict(legs=[dict(name="RELEASE", goal=[*actual[:5], .55], commands=rows)],
                        duration_s=len(rows)*motion.DT)
        if field is not None:
            plan["field_grip"] = field
        plan["legs"][0]["start_command"] = origin
        plan["screen"] = clearance.place_screen(engine, actual, plan["legs"], held,
                                                 height_error_mm=error)
    else:
        raise ValueError("지원하지 않는 동작")
    commands = np.vstack([leg["commands"] for leg in plan["legs"]])
    issue = dp.first_issue(np.arange(1, len(commands)+1)*motion.DT, commands, np.asarray(origin),
                           engine.low, engine.high, engine.steps, 30, engine.speeds)
    if issue:
        raise ValueError(f"드라이버 추종 사전 검사 {issue}")
    plan.update(start=list(actual), origin=list(origin), low=engine.low.tolist(), high=engine.high.tolist())
    return plan


def serve():
    from direct_plan import APP, PolicyRunner
    from policy_runner import emit
    runner = PolicyRunner(APP/"motion_001")
    try:
        engine = ruler.Engine(runner)
        emit(dict(schema=SCHEMA, pid=os.getpid()))
        for line in sys.stdin:
            request = json.loads(line)
            try:
                emit(dict(seq=request["seq"], result=prepare(engine, request)))
            except (ValueError, RuntimeError) as exc:
                emit(dict(seq=request["seq"], rejected=str(exc)))
    finally:
        runner.env.close()


class Planner(ruler.Planner):
    pending_until = None

    def __enter__(self):
        self.child = ruler.JsonProcess(self.interpreter, str(Path(__file__).resolve()), "--planner")
        try:
            meta = self.child.receive(90.)
            if meta != dict(schema=SCHEMA, pid=self.child.proc.pid):
                raise RuntimeError("파지 계획기 응답 불일치")
            return self
        except BaseException:
            self.child.close()
            raise

    def start(self, op, settings, start, origin=None, payload=None):
        """Use the existing geometry process and its reply reader, with one request in flight."""
        self.check()
        if self.pending_until is not None:
            raise RuntimeError("계산 중인 경로가 있습니다")
        self.seq += 1
        request = dict(seq=self.seq, op=op, settings=settings, start=start, origin=origin, payload=payload)
        self.pending_until = time.monotonic()+180.
        self.child.proc.stdin.write(json.dumps(request, allow_nan=False)+"\n")
        self.child.proc.stdin.flush()

    def finish(self):
        if self.pending_until is None:
            raise RuntimeError("요청한 경로가 없습니다")
        reply = self.child.receive(max(0., self.pending_until-time.monotonic()))
        if reply["seq"] != self.seq:
            raise RuntimeError("경로 응답 순서 불일치")
        self.pending_until = None
        if "rejected" in reply:
            raise ValueError(reply["rejected"])
        return reply["result"]

    def compute(self, op, settings, start, origin=None, payload=None):
        self.start(op, settings, start, origin, payload)
        return self.finish()


def show(plan):
    screen = plan["screen"]
    print("경로", " → ".join(x["name"] for x in plan["legs"]),
          f"| 감속 전 {plan['duration_s']:.2f}초 | 모델 최소 판 여유 {screen['floor_mm']:.2f} mm",
          f"| 높이차 반영 {screen['effective_floor_mm']:.2f} mm")
    if "slow_from" in plan:
        print("READY에서 XYZ 연속 접근, HOVER 정지 없음. 속도 상한 50%, 마지막 20%.")
    if "modeled_width_mm" in plan:
        print(f"닫기 한계 {plan['legs'][0]['goal'][-1]:.4f} rad, 예상 폭 {plan['modeled_width_mm']:.2f} mm")
        if plan["legs"][0].get("close_limit"):
            print("접촉 검사로 닫기 범위 제한", plan["legs"][0]["close_limit"])
    if "setdown_gap_mm" in plan:
        print(f"목표점 저속 하강. 큐브 최하단 예상 여유 {plan['setdown_gap_mm']:.2f} mm. 자동 열기 없음.")
    if "destination_mm" in plan:
        if "start_cube_gap_mm" in plan:
            print(f"공중 운반 전용. 현재 큐브 최하단 여유 추정 {plan['start_cube_gap_mm']:.2f} mm")
        print("인양", plan["lift_mm"], "mm | 작업판 도착점 mm", ruler.pair(plan["destination_mm"]),
              "| P2 변환 모델 목표 mm", ruler.pair(plan["destination_model_mm"]))
        print("목표 상공에서 일단 유지. 하강, 열기는 각각 별도 승인. 각도만으로 파지력 확인 불가.")


def stationary(robot, check):
    samples = []
    deadline = time.monotonic()+2.
    while len(samples) < 10 or samples[-1][0]-samples[0][0] < 500_000_000:
        check()
        robot._check_graph(0)
        q = ruler.session.fresh_start(robot, deadline)
        robot.validate_target(q)
        samples.append((robot.feedback_stamp(), list(q)))
    result = teach.summarize(samples)
    if max(result["span_rad"]) > .005:
        raise RuntimeError("정지 자세가 변하고 있습니다. 추가 구동 금지")
    return result


def session_path(path):
    folder = path.resolve()
    if folder.parent != LOGS.resolve() or not folder.name.startswith("pick_"):
        raise ValueError("이 설치의 logs/pick_... 폴더를 지정하세요")
    return folder/"session.json"


def load_session(path):
    data = json.loads(session_path(path).read_bytes())
    if data.get("schema") != SCHEMA or data.get("point_mm") != BOARD:
        raise ValueError("파지 세션 형식 불일치")
    return data


def prior_pacing_identity(identity):
    return dict(identity, hashes=dict(identity["hashes"], **PRE_PACING))


def prior_home_identity(identity):
    return dict(identity, hashes=dict(identity["hashes"], **dict(PRE_DIRECT, pick_cycle=PRE_EMPTY_HOME_VERSION)))


def compatible_records(identity):
    return (identity, dict(identity, hashes=dict(identity["hashes"], **PRE_BOARD_TARGET)),
            dict(identity, hashes=dict(identity["hashes"], **PRE_AIRBORNE)),
            dict(identity, hashes=dict(identity["hashes"], **PRE_HELD)),
            dict(identity, hashes=dict(identity["hashes"], **PRE_DIRECT)),
            prior_home_identity(identity), prior_pacing_identity(identity))


def empty_home_anchor(source, identity):
    """Accept only a stationary, still-open failed pick. Never replay its commands."""
    if source["identity"] not in compatible_records(identity):
        raise ValueError("파지 기록과 현재 장비·모델·자세 또는 코드 불일치")
    if (source["status"] not in ("closed", "grasp_failed", "pregrasp", "height_recorded")
            or source["settings"]["survey"] is not False or source.get("carry_started")
            or "manual" in source or "pregrasp" not in source):
        raise ValueError("인양·수동 교시 전 열린 집게로 정지한 파지 회차만 빈 판 복귀 가능")
    opened = _numbers(source["pregrasp"]["joints_rad"], 6, "pregrasp")
    stopped = source["closed"] if source["status"] == "closed" else source.get("closed", source["pregrasp"])
    anchor = list(_numbers(stopped["joints_rad"], 6, "stopped"))
    cycle.near(anchor[:5], opened[:5], motion.HOLD_DRIFT, "파지 전후 팔 변위", names=cycle.JOINTS[:5])
    if (abs(anchor[-1]-.55) > cycle.SETTLE_TOLERANCE or abs(opened[-1]-anchor[-1]) > MIN_CLOSE_RAD):
        raise ValueError("기록상 닫힌 집게 또는 파지 가능성. 빈 판 복귀 금지")
    return anchor


def retry_anchor(source, identity, settings):
    """Use an unchanged open failure as a reference, never play back a CLOSE."""
    if (source["settings"] != settings or source["status"] != "grasp_failed"
            or "closed" not in source or "grasp_failure" not in source):
        raise ValueError("집게가 열린 채 정지한 실패 기록만 재시도 가능합니다")
    anchor = empty_home_anchor(source, identity)
    cycle.direct.validate_start_unchanged(source["pregrasp"]["joints_rad"], anchor)
    held = list(_numbers(source["closed_command"], 6, "held"))
    original = list(_numbers(source["pregrasp_command"], 6, "pregrasp command"))
    if (held[:5] != original[:5] or abs(original[-1]-.55) > cycle.SETTLE_TOLERANCE
            or abs(anchor[-1]-held[-1]) > cycle.SETTLE_TOLERANCE):
        raise ValueError("실패 전후 유지 명령 불일치")
    return anchor, held


def held_anchor(source, identity, settings, events):
    """Recover only a completed CLOSE with its own acknowledged loaded hold."""
    old = dict(identity, hashes=dict(identity["hashes"], **PRE_HELD))
    legacy = source["identity"] == old and source["status"] == "grasp_failed"
    candidate = source["identity"] == identity and source["status"] == "contact_candidate"
    if (not (legacy or candidate) or source["settings"] != settings or settings["survey"]
            or not destination_matches(settings, settings.get("destination_model_mm"))
            or "manual" in source or source.get("carry_started") or "payload" in source):
        raise ValueError("미인양 접촉 회차 또는 장비·모델·설정 불일치")
    opened = list(_numbers(source["pregrasp"]["joints_rad"], 6, "pregrasp"))
    closed = list(_numbers(source["closed"]["joints_rad"], 6, "closed"))
    command = list(_numbers(source["closed_command"], 6, "closed command"))
    if (not motion.contact_candidate(closed[-1], command[-1])
            or abs(opened[-1]-.55) > cycle.SETTLE_TOLERANCE
            or source["pregrasp_command"][:5] != command[:5]):
        raise ValueError("실측 접촉각 또는 직전 유지 명령 불일치")
    cycle.near(closed[:5], opened[:5], motion.HOLD_DRIFT, "닫는 중 팔 변위", names=cycle.JOINTS[:5])
    limit = stopped = None
    for row in events:
        event = row["event"]
        if event in ("armed", "stage", "aborted", "pick_interrupted"):
            limit = stopped = None
        elif event in ("close_limited", "contact_stop"):
            limit = row
        elif event == "stopped":
            stopped = row
        elif stopped and event in ("sent", "manual_rearmed"):
            raise ValueError("파지 후 추가 구동 기록 감지")
    if not stopped or stopped.get("stage") != "CLOSE":
        raise ValueError("닫기 종료 및 드라이버 유지 확인 기록 누락")
    ack = stopped["hold"]
    if (ack["stamp_ns"] <= 0 or stopped["feedback_stamp_ns"] <= ack["stamp_ns"]
            or list(_numbers(ack["command"], 6, "driver hold")) != command):
        raise ValueError("드라이버가 확인한 유지 명령과 저장값 불일치")
    if legacy and (not limit or limit["event"] != "close_limited"
                   or limit["reason"] != source.get("grasp_failure")
                   or limit["last_rad"] != command[-1] or limit["waited_s"] < motion.STALL_S
                   or abs(limit["measured_rad"]-closed[-1]) > .005):
        raise ValueError("기존 회차의 정체 사유 또는 실측 파지값 불일치")
    cycle.direct.validate_start_unchanged(closed, _numbers(stopped["joints_rad"], 6, "stopped"))
    return closed, command, stopped["feedback_stamp_ns"]


def airborne_anchor(source, identity, settings, events):
    """Accept only a failed final LIFT settle, with its saved cube attachment."""
    old = dict(identity, hashes=dict(identity["hashes"], **PRE_AIRBORNE))
    payload = source["payload"]
    if (source["identity"] not in (identity, old) or source["settings"] != settings
            or settings["survey"] or not destination_matches(settings, payload["destination_model_mm"])
            or source.get("status") != "carrying" or not source.get("carry_started")
            or not source.get("grip_confirmed") or not source.get("driver_gid")
            or "destination_command" in source or "airborne_source" in source):
        raise ValueError("인양 중단 회차·파지 확인·목표점 또는 장비 불일치")
    field = payload["held_data"]["field_grip"]
    if ("airborne_anchor_rad" in field or not motion.contact_candidate(field["measured_rad"], field["command_rad"])
            or source["closed_command"][-1] != field["command_rad"]):
        raise ValueError("원래 파지 명령 확인 실패")
    stage = sent = interrupted = None
    for row in events:
        event = row["event"]
        if event in ("armed", "stage"):
            stage = row.get("name")
            sent = interrupted = None
        elif event == "sent":
            sent, interrupted = row, None
        elif event == "pick_interrupted":
            interrupted = row
        elif event in ("arrived", "stopped", "manual_rearmed"):
            stage = sent = interrupted = None
    if (stage != "LIFT" or not interrupted or not sent or sent.get("stage") != stage
            or interrupted.get("stage") != stage or interrupted.get("phase") != "sent"
            or not interrupted["reason"].startswith("LIFT 정착 실패")
            or interrupted["progress"] != interrupted["total_steps"] or interrupted["dwell_left"] != 1
            or sent["command_rad"] != interrupted["last_sent_rad"]
            or sent["command_rad"][-1] != field["command_rad"]
            or "stop_error" in interrupted):
        raise ValueError("마지막 인양 정착 중단 기록이 아닙니다. 재개 금지")
    anchor = list(_numbers(interrupted["joints_rad"], 6, "lift feedback"))
    goal = _numbers(interrupted["goal_rad"], 6, "lift goal")
    motion.check_load(field, anchor[-1], sent["command_rad"][-1])
    for i, (q, target) in enumerate(zip(anchor, goal)):
        if abs(q-target) > (motion.HOLD_AT if i == motion.SHOULDER else cycle.SETTLE_TOLERANCE):
            raise ValueError("인양 중단 시 어깨 외 추종 이탈 또는 인양 오차 초과")
    return anchor, interrupted["feedback_stamp_ns"]


def airborne_payload(source, anchor, current):
    cycle.near(current, anchor, motion.HOLD_DRIFT, "정지 후 관절 변위")
    payload = source["payload"]
    held = payload["held_data"]
    prior = held["field_grip"]
    field = dict(prior, prior_command_rad=prior["command_rad"],
                 command_rad=current[-1], airborne_anchor_rad=current[-1])
    motion.check_load(field, current[-1], current[-1])
    return dict(payload, held_data=dict(held, field_grip=field))


def grip_reference(folder, identity, settings):
    """Read a single stop angle, never XY, arm targets or commands from a grasp."""
    folder = folder.resolve()
    if folder.parent != LOGS.resolve():
        raise ValueError("이 설치의 파지 또는 교시 회차 폴더가 필요합니다")
    if folder.name.startswith("grasp_teach_"):
        pair = json.loads((folder/"pair.json").read_bytes())
        if (pair.get("schema") != "grasp_teach_v1" or pair["point_mm"] != BOARD
                or pair["offset_mm"] != settings["offset_mm"]
                or pair["joint_names"] != list(cycle.JOINTS)
                or pair["identity"]["rig"] != identity["rig"]
                or pair.get("ready_sha256") != identity["hashes"]["ready_zip"]
                or "robot.v1.json" not in pair["identity"]["hashes"]
                or any(identity["hashes"].get(k) != v for k, v in pair["identity"]["hashes"].items())):
            raise ValueError("교시 기록의 장비, 보정값 또는 READY 불일치")
        opened = _numbers(pair["open"]["joints_rad"], 6, "open")
        contact = _numbers(pair["contact"]["joints_rad"], 6, "contact")
        if pair["comparison"].get("warning") or opened[-1]-contact[-1] <= MIN_CLOSE_RAD:
            print(f"교시값 보류 (열림 {opened[-1]:.5f}, 접촉 {contact[-1]:.5f} rad). 현재 경로의 닫기 한계를 사용합니다.")
            return None
    else:
        old = load_session(folder)
        # The pickup reference does not depend on the later drop-off point.
        def pickup_settings(values):
            return {k: v for k,v in values.items() if k not in ("destination_board_mm", "destination_model_mm")}
        if (old["identity"] not in compatible_records(identity)
                or pickup_settings(old["settings"]) != pickup_settings(settings)
                or old.get("grasp_failure") or not old.get("grip_confirmed")):
            raise ValueError("동일 조건에서 CHECK로 확인된 파지 회차만 사용 가능합니다")
        opened = _numbers(old["pregrasp"]["joints_rad"], 6, "open")
        contact = _numbers(old["closed"]["joints_rad"], 6, "contact")
        held = _numbers(old["closed_command"], 6, "closed command")
        if motion.contact_candidate(contact[-1], held[-1]):
            return held[-1]
    if not 0. < contact[-1] < opened[-1]-MIN_CLOSE_RAD:
        raise ValueError("저장된 파지 각도 또는 닫힘 변화 오류")
    return contact[-1]


def verify_height_source(survey, identity, settings):
    """Only migrate calibrated height, not a previously planned or started movement."""
    if survey["identity"] != identity:
        previous = dict(identity, hashes=dict(identity["hashes"], **PRE_RANDOM_BOARD))
        if (survey.get("survey_home") is not True
                or survey["identity"] not in (*compatible_records(identity), *compatible_records(previous))):
            raise ValueError("높이 측정 회차와 현재 모델, 설정 또는 자세 기록이 다릅니다")
    previous = survey["settings"]
    if (previous["survey"] is not True or survey["status"] != "survey_measured"
            or previous["offset_mm"] != settings["offset_mm"]):
        raise ValueError("빈 판 측정 회차 또는 XY 보정 불일치")
    tip, measured, diff = _numbers([survey["survey_pose"]["model"]["tip_mm"],
                                    survey["measured_tip_mm"], survey["measured_error_mm"]], 3, "survey")
    if (measured < 5. or not 0. <= diff <= 25. or abs(tip-measured-diff) > .001
            or settings["height_error_mm"] != diff):
        raise ValueError("기존 높이 보정값 불일치")


def close_failure(plan, opened, closed, last):
    """Rule out inadequate motion before asking the operator about actual contact."""
    if plan.get("close_limited"):
        return plan["close_limited"]
    delta = opened[-1]-closed[-1]
    if delta <= MIN_CLOSE_RAD:
        return f"닫힘 변화 {delta:.4f} rad 부족 (최소 {MIN_CLOSE_RAD:g} rad 초과 필요)"
    if motion.contact_candidate(closed[-1], last[-1]):
        return None
    if plan.get("contact_stop"):
        return "정지한 뒤 실측 접촉각 또는 유지 명령 이탈"
    if abs(closed[-1]-last[-1]) > motion.HOLD_DRIFT:
        return "실측 집게 각도가 운반 가능한 유지 범위를 벗어났습니다"
    return None


def terminal_prompt(message, record, *, expected=None):
    """Read a fresh, complete ASCII line. Never repair a damaged approval."""
    import termios
    fd = sys.stdin.fileno()
    if not os.isatty(fd) or not termios.tcgetattr(fd)[3] & termios.ICANON:
        raise RuntimeError("줄 단위 입력이 가능한 대화형 터미널 필요")
    while True:
        termios.tcflush(fd, termios.TCIFLUSH)
        print(message, end="", flush=True)
        line = os.read(fd, 128)
        if not line:
            raise EOFError
        if not line.endswith(b"\n") or any(c < 32 or c > 126 for c in line[:-1]):
            record("input_rejected", reason="invalid_terminal_line", byte_count=len(line))
            print("입력 깨짐 또는 비영문 문자 감지. 승인하지 않았습니다. 영문 키보드로 다시 입력하세요.")
            continue
        value = line[:-1].decode("ascii").strip()
        if expected and value and value != expected:
            record("input_rejected", reason="unexpected_confirmation")
            print(f"승인하지 않았습니다. {expected} 또는 취소하려면 Enter를 입력하세요.")
            continue
        return value


def saved_survey_reading(source, events):
    """Only reuse a measurement when no motor session followed its HOME plan."""
    phase = None
    for event in events:
        if event.get("event") == "session" and event.get("status") == "survey_measured":
            phase = "measured"
        elif phase == "measured" and event.get("event") == "plan" and event.get("operation") == "home":
            phase = "pending"
        elif phase == "pending" and event.get("event") == "aborted" and event.get("error_type") == "UnicodeDecodeError":
            phase = "input_error"
        elif phase == "pending" and event.get("event") == "input_rejected":
            continue
        elif phase is not None:
            raise ValueError("HOME 구동 이력 또는 알 수 없는 이벤트 감지. 자동 재개 금지")
    if phase not in ("pending", "input_error"):
        raise ValueError("측정 후 HOME 승인 대기 기록을 확인할 수 없습니다")
    tip, measured, diff = _numbers([source["survey_pose"]["model"]["tip_mm"],
                                    source["measured_tip_mm"], source["measured_error_mm"]], 3, "survey")
    if measured < 5. or not 0. <= diff <= 25. or abs(tip-measured-diff) > 1e-6:
        raise ValueError("기존 빈 판 측정값 불일치")
    return measured, diff


def survey_anchor(source, identity):
    settings = source["settings"]
    measured = source["status"] == "survey_measured"
    if (settings["survey"] is not True or settings["height_error_mm"] != 0.
            or settings["z_mm"] != 0. or source["status"] not in ("survey_pose_saved", "survey_measured")
            or source.get("survey_home") or ("measured_tip_mm" in source) != measured):
        raise ValueError("측정 자세에서 정지한 미복귀 빈 판 회차만 재개할 수 있습니다")
    prior = prior_pacing_identity(identity)
    compatible = [*compatible_records(identity),
                  dict(prior, hashes=dict(prior["hashes"], pick_cycle=PRE_TTY_VERSION))]
    if not measured:
        compatible.append(dict(prior, hashes=dict(prior["hashes"], pick_cycle=PRE_RETRY_VERSION)))
    if source["identity"] not in compatible:
        raise ValueError("빈 판 기록과 장비·모델·자세 또는 제어 코드 불일치")
    ruler.coordinates(BOARD, settings["offset_mm"])
    q = list(_numbers(source["survey_pose"]["joints_rad"], 6, "survey pose"))
    if abs(q[-1]-.55) > cycle.SETTLE_TOLERANCE:
        raise ValueError("측정 자세의 집게 열림 미확인")
    return q


def read_survey_height(tip, prompt, record):
    if not math.isfinite(tip) or tip < 5.:
        raise ValueError("빈 판 측정 자세의 모델 높이 오류")
    while True:
        raw = prompt("작업판 윗면에서 양쪽 집게 중 가장 낮은 끝까지 실측 mm, Enter 기록만 > ")
        if not raw:
            return None
        try:
            measured = float(raw)
        except ValueError:
            measured = math.nan
        diff = tip-measured
        valid = math.isfinite(measured) and measured >= 5. and 0. <= diff <= 25.
        record("survey_input", entered=raw[:32], model_tip_mm=tip, accepted=valid)
        if valid:
            print(f"실측 {measured:.3f} mm | 모델 {tip:.3f} mm | 높이차 {diff:+.3f} mm")
            return measured, diff
        print(f"입력 {raw[:32]!r} 거부. 실측 5 mm 이상, 모델 - 실측 0~25 mm 필요. "
              "단위 없이 실측값을 다시 입력하세요. 이동 없음.")


def settings_for(args):
    if args.offset is None or not args.home_zip or not args.ready_zip:
        raise ValueError("HOME·READY ZIP과 --offset X Y를 명시하세요")
    ruler.coordinates(BOARD, args.offset)
    error = args.height_error_mm
    if args.survey:
        if error is not None or args.z_mm or args.height_from:
            raise ValueError("빈 판 측정과 별도 높이 보정을 혼용할 수 없습니다")
        error = 0.
    elif args.height_from:
        survey = load_session(args.height_from)
        if (not survey["settings"]["survey"] or survey["status"] != "survey_measured"
                or survey["settings"]["offset_mm"] != args.offset):
            raise ValueError("동일 오프셋의 완료된 빈 판 높이 기록 필요")
        error = survey["measured_error_mm"]
    if error is None or not 0 <= error <= 25 or not -5 <= args.z_mm <= 5:
        raise ValueError("빈 판에서 확인한 --height-from 또는 --height-error-mm 0~25 필요. Z 미세 조정 ±5 mm")
    if args.execute and not args.survey and not args.height_from:
        raise ValueError("저공 실기에는 동일 설정의 실측 --height-from 회차가 필요합니다")
    board_target = list(_numbers(args.destination_mm or DESTINATION_BOARD_MM, 2, "작업판 도착점 mm"))
    return dict(home_zip=str(args.home_zip.resolve()), ready_zip=str(args.ready_zip.resolve()),
                offset_mm=args.offset, z_mm=args.z_mm, height_error_mm=error, survey=args.survey,
                destination_board_mm=board_target, destination_model_mm=pick_carry.board_target_mm(board_target))


def run_session(args, data, path, record, planner):
    settings = data["settings"]
    manual, resume = bool(args.manual_session), bool(args.resume)
    continuing = bool(args.resume_held)
    airborne = bool(args.resume_airborne)
    os.environ["JETSON_CUBE_DRIVER_CONFIG"] = str(CONFIG/"driver.joints.yaml")
    signatures, hashes, expected, identity = ruler.preflight(record)
    for key in ("home_zip", "ready_zip"):
        archive = Path(settings[key])
        signatures[archive] = ruler.signature(archive)
        identity["hashes"][key] = cycle.direct.digest(archive)
    for name in ("pick_cycle", "pick_motion", "pick_path", "pick_clearance", "pick_carry", "pose_cycle"):
        script = Path(__file__).with_name(name+".py")
        signatures[script] = ruler.signature(script)
        identity["hashes"][name] = cycle.direct.digest(script)
    if args.height_from:
        verify_height_source(load_session(args.height_from), identity, settings)
    if args.retry_close_from:
        source = load_session(args.retry_close_from)
        anchor, held_command = retry_anchor(source, identity, settings)
        data["retry_source"] = str(args.retry_close_from.resolve())
    if continuing:
        source = load_session(args.resume_held)
        source_dir = session_path(args.resume_held).parent
        claim = source_dir/"carry_started.json"
        if claim.exists():
            raise ValueError("이미 운반을 시작한 회차입니다. 재전송 금지")
        with (source_dir/"events.jsonl").open("rb") as log:
            anchor, held_command, last_stamp = held_anchor(source, identity, settings,
                                                          (json.loads(line) for line in log))
        data["held_source"] = str(source_dir)
        for key in ("pregrasp", "closed", "pregrasp_command", "closed_command"):
            data[key] = source[key]
    if airborne:
        source = load_session(args.resume_airborne)
        source_dir = session_path(args.resume_airborne).parent
        claim = source_dir/"airborne_started.json"
        if claim.exists():
            raise ValueError("이미 공중 운반을 시작한 회차입니다. 재전송 금지")
        with (source_dir/"events.jsonl").open("rb") as log:
            anchor, last_stamp = airborne_anchor(source, identity, settings,
                                                (json.loads(line) for line in log))
        data["airborne_source"] = str(source_dir)
        for key in ("pregrasp", "closed", "pregrasp_command", "closed_command"):
            data[key] = source[key]
    confirmed = None
    if args.grip_from:
        confirmed = grip_reference(args.grip_from, identity, settings)
        data["grip_reference"] = dict(source=str(args.grip_from.resolve()), confirmed_rad=confirmed)
        if confirmed is not None:
            print(f"저장된 집게 각도 {confirmed:.5f} rad. 현재 경로의 허용 범위 내에서만 사용합니다.")
    if args.empty_home_from:
        source = load_session(args.empty_home_from)
        if source["settings"] != settings:
            raise ValueError("복귀 중 원본 설정 변경 감지")
        anchor = empty_home_anchor(source, identity)
    saved_height = None
    if args.resume_survey:
        source = load_session(args.resume_survey)
        if source["settings"] != settings:
            raise ValueError("빈 판 회차 설정 변경 감지")
        anchor = survey_anchor(source, identity)
        if source["status"] == "survey_measured":
            with session_path(args.resume_survey).with_name("events.jsonl").open("rb") as log:
                saved_height = saved_survey_reading(source, (json.loads(line) for line in log))
    if manual or resume:
        if data.get("identity") != identity or settings["survey"] or "pregrasp" not in data:
            raise ValueError("저장된 파지 회차와 현재 설정 불일치")
        if data.get("carry_started") or (resume and data["status"] != "manual_saved"):
            raise ValueError("수동 기록된 미인양 회차만 다시 계획할 수 있습니다")
    data["identity"] = identity
    def save(status):
        data["status"] = status
        ruler.save(path, data)
        record("session", status=status)
    def prompt(message, *, expected=None):
        return terminal_prompt(message, record, expected=expected)

    with RobotIO(CONFIG/"robot.v1.json", enable_motion=args.execute) as robot:
        profile = cycle.direct.verify_driver(robot, hashes, expected, record)
        gid = ruler.endpoint(robot)
        if (continuing or airborne) and source.get("driver_gid", gid.hex()) != gid.hex():
            raise ValueError("기록 이후 드라이버 교체 감지. 파지 재개 금지")
        data["driver_gid"] = gid.hex()
        if args.execute:
            if profile.get("fix4_settled_hold") is not True:
                raise ValueError("정착 유지 지원 드라이버 필요")
            robot.prepare_settled_hold()
        if ruler.measure_feedback(robot, 2.)["maximum_interval_s"] > robot.max_age:
            raise RuntimeError("관절 피드백 간격 초과")

        def check():
            planner.check()
            if ruler.endpoint(robot) != gid:
                raise RuntimeError("드라이버 교체 감지")
            for file, original in signatures.items():
                if ruler.signature(file) != original:
                    raise RuntimeError(f"계획 이후 변경된 파일 {file.name}")

        def snapshot(name, anchor=None, frame=None):
            sample = stationary(robot, check)
            q = sample["joints_rad"]
            if anchor is not None:
                cycle.near(q, anchor, .005, "정지 후 변위")
            data[name] = sample
            save(name+"_saved")
            print(name, "실측 6축 rad", [round(x, 6) for x in q])
            sample["model"] = planner.compute("pose", settings, q)
            print(f"집게 최하단 모델 높이 {sample['model']['tip_mm']:.2f} mm")
            if name not in ("survey_pose", "destination"):
                error = (data["payload"]["destination_height_error_mm"] if name in ("placed", "released")
                         else settings["height_error_mm"])
                sample["estimated_tip_mm"] = sample["model"]["tip_mm"]-error
                print(f"높이차 반영 집게 최하단 추정 {sample['estimated_tip_mm']:.2f} mm")
            ruler.save(path, data)
            if args.frames and frame:
                teach.capture_frame(robot, gid, path.parent, frame, q)
            return q

        def approve_plan(op, q, plan):
            check()
            if op in ("carry", "airborne", "place") and not destination_matches(settings, plan["destination_model_mm"]):
                raise ValueError("저장된 작업판 도착점과 경로 목표 불일치")
            motion.validate(plan, op, q, robot, profile)
            record("plan", operation=op, plan=plan)
            show(plan)
            return plan

        def build(op, q, origin=None):
            check()
            return approve_plan(op, q, planner.compute(op, settings, q, origin, data.get("payload")))

        def failed(reason, *, announced=False):
            data["grasp_failure"] = reason
            save("grasp_failed")
            record("grasp_failed", reason=reason, lift_allowed=False)
            if not announced:
                print(f"파지 실패 또는 확인 불가. {reason}. 인양하지 않습니다.", flush=True)
            print("CHECK 생략. 토크가 유지될 수 있습니다. 수동 기록 폴더", path.parent, flush=True)

        def finish_survey(q):
            print("빈 판 전용. 손·자를 넣지 마세요. 영역 밖에서 미리 설치한 눈금이나 측면 영상으로 확인하세요.")
            tip = data["survey_pose"]["model"]["tip_mm"]
            if saved_height and abs(tip-sum(saved_height)) <= .001:
                reading = saved_height
                print(f"저장한 실측 {reading[0]:.3f} mm | 높이차 {reading[1]:+.3f} mm 재사용")
                record("survey_height_reused", source=data["survey_source"], measured_tip_mm=reading[0])
            else:
                if saved_height:
                    print("모델 높이가 달라졌습니다. 외부 눈금에서 현재 높이를 다시 확인하세요.")
                reading = read_survey_height(tip, prompt, record)
            if reading is None:
                return
            measured, diff = reading
            actual = stationary(robot, check)["joints_rad"]
            cycle.direct.validate_start_unchanged(q, actual)
            data.update(measured_tip_mm=measured, measured_error_mm=diff)
            save("survey_measured")
            print("측정 저장 완료. 다음 회차에 --height-from", path.parent)
            back = planner.compute("home", dict(settings, height_error_mm=diff), actual)
            motion.validate(back, "home", actual, robot, profile)
            check()
            show(back)
            record("plan", operation="home", plan=back)
            if prompt("판·집게가 비어 있고 복귀 경로와 정지 수단 확인 후 HOME 입력, Enter 종료 > ",
                      expected="HOME") == "HOME":
                record("survey_home_approved")
                cycle.follow(robot, back, check, record)
                data["survey_home"] = True
                ruler.save(path, data)
                print("다음 명령에 사용할 빈 판 측정 회차")
                print(f"survey={path.parent}")

        if args.empty_home_from:
            print("빈 판 단독 복귀. 큐브 유무를 자동으로 감지하지 않습니다. 닫기·파지·인양 없음.")
            q = stationary(robot, check)["joints_rad"]
            cycle.direct.validate_start_unchanged(anchor, q)
            data["start_rad"] = q
            save("empty_home_planning")
            back = planner.compute("empty_home", settings, q)
            approve_plan("home", q, back)
            if not args.execute:
                save("empty_home_checked")
                print("빈 판 가정 경로 검사 완료. 모터 출력 없음.")
                return
            if prompt("판·집게·전체 경로가 비고 손과 지지대가 빠졌으며 정지 수단 확인 시 EMPTY HOME, Enter 취소 > ",
                      expected="EMPTY HOME") != "EMPTY HOME":
                save("cancelled")
                return
            save("empty_home_approved")
            cycle.follow(robot, back, check, record)
            save("empty_home_completed")
            return

        if args.resume_survey:
            print("빈 판 측정 재개. 접근 동작 반복 없음. 기존 자세와 현재 실측을 비교합니다.")
            q = snapshot("survey_pose", anchor)
            if abs(q[-1]-.55) > cycle.SETTLE_TOLERANCE:
                raise ValueError("현재 집게 열림 미확인")
            if args.execute:
                finish_survey(q)
            return

        if manual:
            print("읽기 전용입니다. 전 축 기계 지지, 구동 차단, 재기동 방지와 토크 해제를 현장에서 확인하세요.")
            print("지지 상태에서 큐브를 판에 둔 채 양 패드를 가볍게 맞추세요. 토크 상태는 자동 감지되지 않습니다.")
            if prompt("조건을 확인하고 자세가 고정되면 OFF 입력, Enter 취소 > ") != "OFF":
                return
            if "manual" in data:
                data.setdefault("previous_manual", []).append(data["manual"])
            q = snapshot("manual", frame="contact" if "closed" not in data else None)
            data["manual_minus_open"] = teach.difference(data["pregrasp"]["model"], data["manual"]["model"])
            if "closed" in data:
                data["manual_minus_closed"] = teach.difference(data["closed"]["model"], data["manual"]["model"])
            save("manual_saved")
            print("교시 기록 완료. 이 명령에서는 토크를 켜거나 이동하지 않습니다.")
            return

        if airborne:
            print("공중 운반 전용. HOME·READY·닫기·인양을 생략합니다. 새 실측으로 경로 계산 중.")
            q = stationary(robot, check)["joints_rad"]
            if robot.feedback_stamp() <= last_stamp:
                raise ValueError("인양 중단 이후의 새 관절 피드백 확인 실패")
            data["payload"] = airborne_payload(source, anchor, q)
            data["start_rad"] = q
            last = q.copy()
            save("airborne_planning")
            print("공중 출발 실측 rad", [round(x, 6) for x in q])
            print("집게는 현재 각도로 유지합니다. 정지 전 닫기 명령은 복원하지 않습니다.")
        elif continuing:
            print("실측 파지 재개. HOME·READY·접근·다시 닫기 없음. 기존 집게 유지 명령 사용.")
            q = stationary(robot, check)["joints_rad"]
            if robot.feedback_stamp() <= last_stamp:
                raise ValueError("파지 이후의 새 관절 피드백 확인 실패")
            cycle.direct.validate_start_unchanged(anchor, q)
            last = held_command
            data["start_rad"] = q
            data["payload"] = dict(field_candidate=True)
            save("held_planning")
            print(f"현재 집게 {q[-1]:.6f} rad | 기존 유지 명령 {last[-1]:.6f} rad")
        elif args.retry_close_from:
            print("열린 집게 재시도. HOME·READY·접근 생략. 큐브와 팔 위치가 그대로일 때만 진행하세요.")
            last = held_command
            data["pregrasp_command"] = last
            q = snapshot("pregrasp", anchor)
            cycle.direct.validate_start_unchanged(source["pregrasp"]["joints_rad"], q)
            data["start_rad"] = q
        elif resume:
            q = stationary(robot, check)["joints_rad"]
            cycle.direct.validate_start_unchanged(data["manual"]["joints_rad"], q)
            print("수동 기록과 새 실측 일치. 운반 경로를 실측에서 다시 계산합니다.")
            last = q
        else:
            q = ruler.session.fresh_start(robot, time.monotonic()+1.)
            data["start_rad"] = q
            save("planning")
            approach = build("approach", q)
            if not args.execute:
                save("checked")
                return
            if settings["survey"]:
                token = "EMPTY BOARD"
                print("높이 측정 전용. 작업판에서 큐브와 장애물을 치우세요. 닫기와 인양은 없습니다.")
            else:
                token = "APPROACH"
                print("25 mm 큐브 중심 (280, 0) mm, 빈 집게. 접근 보정 mm", settings["offset_mm"],
                      "높이차 mm", settings["height_error_mm"], "Z 미세 조정 mm", settings["z_mm"])
                print("작업판 도착점 mm", ruler.pair(settings["destination_board_mm"]),
                      "| P2 변환 모델 목표 mm", ruler.pair(settings["destination_model_mm"]))
                if args.frames:
                    teach.capture_frame(robot, gid, path.parent, "mark", q)
            if prompt(f"작업 영역·간섭·정지 수단 확인 후 {token} 입력, Enter 취소 > ") != token:
                save("cancelled")
                return
            save("approaching")
            held, last = motion.run(robot, approach, check, record)
            key = "survey_pose" if settings["survey"] else "pregrasp"
            data["pregrasp_command"] = last
            q = snapshot(key, held)
            if settings["survey"]:
                if args.frames:
                    teach.capture_frame(robot, gid, path.parent, "open", q)
                finish_survey(q)
                return
        if not (resume or continuing or airborne):
            save("pregrasp")
            check()
            planner.start("close", settings, q, last, dict(confirmed_rad=confirmed))
            record("close_preplan_started", joints_rad=q)
            print("열린 자세 기록 완료. 집게 경로 준비 중입니다. 승인 전에는 닫지 않습니다.", flush=True)
            if args.frames:
                teach.capture_frame(robot, gid, path.parent, "open", q)
            try:
                close = planner.finish()
                if close["origin"] != [*last[:5], q[-1]]:
                    raise RuntimeError("닫기 시작 명령 불일치")
                approve_plan("close", q, close)
                if q[-1]-close["legs"][0]["goal"][-1] <= MIN_CLOSE_RAD:
                    raise ValueError("검사를 통과한 닫기 거리가 부족합니다")
            except ValueError as exc:
                failed(f"닫기 경로 검사 거부. {exc}")
                return
            record("close_prepared", start_rad=q, free_until_rad=close["screen"]["free_until_rad"])
            print(f"집게 실측 {q[-1]:.5f} → 첫 명령 {close['legs'][0]['commands'][0][-1]:.5f} rad")
            print("닫기 직전 정지. 토크 유지 중. 위치·높이가 틀리면 Enter로 종료하세요.")
            answer = prompt("양 패드 정렬 시 CLOSE, 높이 기록은 실제 최하단 mm 숫자, Enter 종료 > ")
            if answer and answer != "CLOSE":
                measured = float(answer)
                if not math.isfinite(measured) or not 0 <= measured <= 100:
                    raise ValueError("측정 높이 범위 오류")
                sample = data["pregrasp"]
                diff = sample["estimated_tip_mm"]-measured
                data["height_check"] = dict(measured_mm=measured, estimate_minus_measured_mm=diff)
                save("height_recorded")
                print(f"모델 추정보다 실제 집게가 {diff:+.2f} mm 낮습니다. 추가 이동 없이 종료.")
                if measured >= 5. and abs(settings["z_mm"]+diff) <= 5.:
                    print(f"기존 높이 회차 기준 다음 --z-mm 후보 {settings['z_mm']+diff:+.2f}. 자동 적용 없음.")
                else:
                    print("작업판 여유 또는 보정 범위 초과. 빈 판에서 높이 재측정 필요.")
                return
            if answer != "CLOSE":
                return
            record("close_requested")
            save("closing")
            # run() checks a fresh, post-approval sample and the rearm sample.
            held, last = motion.run(robot, close, check, record)
            data["closed_command"] = last
            q = snapshot("closed", held)
            data["closed_minus_open"] = teach.difference(data["pregrasp"]["model"], data["closed"]["model"])
            save("closed")
            reason = close_failure(close, data["pregrasp"]["joints_rad"], q, last)
            contact = not reason and motion.contact_candidate(q[-1], last[-1])
            if not reason and not contact:
                try:
                    planner.compute("grip", settings, q)
                except ValueError as exc:
                    reason = str(exc)
            if reason:
                failed(reason, announced=bool(close.get("close_limited")))
            elif contact:
                save("contact_candidate")
                print(f"실측 파지 후보 {q[-1]:.6f} rad. 각도만으로 파지력을 확인할 수 없습니다.")
            else:
                print("닫힘 및 모델 접촉 조건 통과. 실제 파지 여부는 육안으로 확인하세요.", flush=True)
            if args.frames:
                teach.capture_frame(robot, gid, path.parent, "contact", q)
            if reason:
                return
            print("인양 전 정지. 육안으로 양쪽 패드 접촉과 큐브 지지 상태를 확인하세요.")
            if prompt("잡혔으면 CHECK 입력으로 운반 계획 확인, 실패 시 MANUAL 또는 Enter 종료 > ") != "CHECK":
                print("구동 종료. 토크 해제 여부는 별도 확인해야 합니다. 수동 기록 폴더", path.parent)
                return
            data["grip_confirmed"] = True
            if contact:
                data["payload"] = dict(field_candidate=True)
            ruler.save(path, data)
            record("grip_confirmed", measured_rad=q[-1])
        if data["pregrasp"]["joints_rad"][-1]-q[-1] <= MIN_CLOSE_RAD:
            raise ValueError("닫힘 변화가 부족합니다. 인양하지 않습니다")
        fresh = q if continuing or airborne else stationary(robot, check)["joints_rad"]
        cycle.direct.validate_start_unchanged(q, fresh)
        carry = build("airborne" if airborne else "carry", fresh, last)
        if airborne or data.get("payload", {}).get("field_candidate"):
            if (carry.get("field_grip") is None or carry["origin"] != last
                    or carry["field_grip"]["command_rad"] != last[-1]):
                raise ValueError("기존 실측 파지 유지 명령이 운반 경로와 다릅니다")
        if not args.execute:
            return
        if resume:
            if prompt("전 축 지지, 손과 사람 제거, 재구동 준비 후 HOLD 입력. 현 자세 토크 재인가만 > ") != "HOLD":
                return
            motion.rearm_hold(robot, fresh, check, record)
            current = stationary(robot, check)["joints_rad"]
            cycle.direct.validate_start_unchanged(fresh, current)
            q = current
            carry = build("carry", q, fresh)
        print("손·지지대·장애물이 동작 경로에 없고 낙하 구역이 비었는지 확인하세요.")
        if continuing or airborne:
            print("파지 이후 드라이버·전원·토크를 유지했고 큐브가 양 패드 사이에 고정된 경우에만 진행하세요.")
            if airborne:
                token = "CARRY"
                message = "현재 높이·파지·목표점·낙하 구역·정지 수단 확인 후 CARRY 입력 시 운반만 시작, Enter 취소 > "
            else:
                token = "CHECK"
                message = "목표점·낙하 구역·정지 수단 확인 후 CHECK 입력 시 바로 인양·운반, Enter 취소 > "
            if prompt(message, expected=token) != token:
                return
            if airborne:
                live = stationary(robot, check)["joints_rad"]
                cycle.near(live, anchor, motion.HOLD_DRIFT, "공중 재개 전 변위")
            else:
                live = ruler.session.fresh_start(robot, time.monotonic()+1.)
                cycle.direct.validate_start_unchanged(anchor, live)
            cycle.direct.validate_start_unchanged(fresh, live)
            motion.check_load(carry["field_grip"], live[-1], last[-1])
            check()
            with claim.open("x", encoding="utf8") as receipt:
                json.dump(dict(session=str(path.parent)), receipt)
            data["grip_confirmed"] = True
            record("grip_confirmed", measured_rad=live[-1], command_rad=last[-1], resumed=True)
        elif prompt("실제 파지와 목적지를 확인하고 인양·운반 승인 시 CARRY 입력, Enter 종료 > ") != "CARRY":
            return
        data["payload"] = dict(held_data=carry["held_data"], destination_model_mm=carry["destination_model_mm"])
        data["carry_started"] = True
        save("carrying")
        held, last = motion.run(robot, carry, check, record)
        data["destination_command"] = last
        q = snapshot("destination", held)
        save("destination_hold")
        model_gap = planner.compute("bottom", settings, q, payload=data["payload"])
        print(f"목표 상공 정지. 현 자세의 큐브 최하단 모델 높이 {model_gap:.2f} mm.")
        print("작업 영역 밖에서 미리 설치한 측면 눈금으로 목표판 윗면과 큐브 최하단 간격을 확인하세요.")
        value = prompt("실제 간격 mm 입력, 측정 불가·파지 불안정·목표 불일치 시 Enter 종료 > ")
        if not value:
            return
        real_gap = float(value)
        error = model_gap-real_gap
        if not math.isfinite(real_gap) or real_gap < 15 or not 0 <= error <= 25:
            raise ValueError("목표판 높이 오차 또는 하강 거리 범위 초과")
        data["payload"].update(destination_height_error_mm=error, measured_gap_mm=real_gap)
        save("destination_measured")
        place = build("place", q, last)
        if prompt("큐브 아래가 목표판이고 영역이 비면 PLACE 입력, Enter 종료 > ") != "PLACE":
            return
        save("placing")
        held, last = motion.run(robot, place, check, record)
        q = snapshot("placed", held)
        gap = planner.compute("bottom", settings, q, payload=data["payload"])-error
        data["placed"]["estimated_cube_gap_mm"] = gap
        save("placed_closed")
        print(f"하강 후 실측 관절 기준 큐브-판 추정 간격 {gap:.2f} mm. 접촉 센서값이 아닙니다.")
        if not -.001 <= gap <= 1.:
            raise ValueError("하강 후 목표판 높이 범위 이탈. 추가 하강·열기 금지")
        print("하강 정지, 집게 닫힘 유지. 큐브가 판에 지지됐는지 확인하세요. 미확인 시 열지 마세요.")
        if prompt("바닥 지지 및 정렬 확인 후 RELEASE 입력, Enter 종료 > ") != "RELEASE":
            return
        release = build("release", q, last)
        save("releasing")
        held, last = motion.run(robot, release, check, record)
        snapshot("released", held)
        save("release_hold")
        print("목표점에서 열림 정착 확인. 실제 큐브 위치를 확인하세요. 토크 유지, 자동 복귀 없음.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--planner", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--home-zip", type=Path)
    parser.add_argument("--ready-zip", type=Path)
    parser.add_argument("--offset", nargs=2, type=float)
    parser.add_argument("--destination-mm", nargs=2, type=float, metavar=("X", "Y"),
                        help="작업판 도착점 중심 X Y (mm), 기본 390 0")
    parser.add_argument("--z-mm", type=float, default=0., help="absolute height trim in mm, positive up")
    height = parser.add_mutually_exclusive_group()
    height.add_argument("--height-error-mm", type=float)
    height.add_argument("--height-from", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--survey", action="store_true")
    modes.add_argument("--resume-survey", type=Path, help="빈 판 측정 정지 자세에서 새 실측 및 HOME 복귀")
    modes.add_argument("--empty-home-from", type=Path, help="큐브 제거 후 열린 집게의 파지 회차에서 HOME만 복귀")
    modes.add_argument("--retry-close-from", type=Path, help="자세 변화 없는 열린 집게 실패 기록에서 닫기만 재시도")
    modes.add_argument("--resume-held", type=Path, help="현재 파지 유지 중인 회차에서 CHECK로 인양과 운반 재개")
    modes.add_argument("--resume-airborne", type=Path, help="인양 정착 중단 회차에서 CARRY로 운반만 재개")
    parser.add_argument("--grip-from", type=Path, help="CHECK 확인한 회차 또는 교시 폴더의 집게 각도")
    modes.add_argument("--manual-session", type=Path)
    modes.add_argument("--resume", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true")
    action.add_argument("--check-live", action="store_true")
    parser.add_argument("--frames", action="store_true")
    args = parser.parse_args(argv)
    if args.planner:
        return serve()
    prior = args.manual_session or args.resume
    recovery = args.resume_survey or args.empty_home_from or args.retry_close_from or args.resume_held or args.resume_airborne
    if args.grip_from and (prior or args.resume_survey or args.empty_home_from or args.survey
                           or args.resume_held or args.resume_airborne or not args.execute):
        parser.error("--grip-from은 실기 접근 또는 열린 집게 재시도에서만 사용할 수 있습니다")
    if args.retry_close_from and not args.execute:
        parser.error("--retry-close-from은 --execute와 함께 사용하고 CLOSE 입력 전에 자세를 확인하세요")
    if (prior or recovery) and (args.home_zip or args.ready_zip or args.height_from
                                         or args.height_error_mm is not None or args.z_mm or args.offset
                                         or args.destination_mm is not None):
        parser.error("기존 회차는 그 회차의 원래 설정만 사용합니다")
    if args.manual_session and (args.execute or args.check_live):
        parser.error("수동 기록은 읽기 전용입니다. --execute와 함께 사용할 수 없습니다")
    if args.resume and not (args.execute or args.check_live):
        parser.error("--resume은 --check-live 또는 --execute를 명시하세요")
    if recovery and (args.frames or not (args.execute or args.check_live)):
        parser.error("복귀 모드는 --execute 또는 --check-live만 사용하세요")
    if args.frames and not (args.manual_session or args.execute):
        parser.error("--frames는 자세 기록 시에만 사용하세요")
    if not prior and not recovery:
        settings = settings_for(args)
    if not (prior or args.execute or args.check_live):
        from direct_plan import APP, PolicyRunner
        runner = PolicyRunner(APP/"motion_001")
        try:
            show(prepare(ruler.Engine(runner), dict(op="approach", settings=settings)))
            print("무구동 접근 계획 완료. 닫기와 운반은 실측 후 별도로 계획합니다.")
        finally:
            runner.env.close()
        return
    if not os.environ.get("POLICY_PYTHON") or not sys.stdin.isatty():
        parser.error("driver-python 대화형 터미널 필요")
    import fcntl
    LOGS.mkdir(exist_ok=True)
    with (LOGS/".trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if prior:
            path = session_path(prior)
            data = load_session(prior)
        else:
            if recovery:
                settings = load_session(recovery)["settings"]
            path = Path(tempfile.mkdtemp(prefix="pick_", dir=LOGS))/"session.json"
            data = dict(schema=SCHEMA, settings=settings, point_mm=BOARD, status="created")
            if args.resume_survey:
                data["survey_source"] = str(args.resume_survey.resolve())
            if args.empty_home_from:
                data["empty_home_source"] = str(args.empty_home_from.resolve())
        print("회차 폴더", path.parent, flush=True)
        with (path.parent/"events.jsonl").open("a", encoding="utf8") as stream:
            record = ruler.TrialJournal(stream)
            try:
                with Planner(os.environ["POLICY_PYTHON"]) as planner:
                    run_session(args, data, path, record, planner)
                if args.frames and not prior:
                    teach.collect_frames(data, path)
            except BaseException as exc:
                cycle.log_abort(record, "aborted", exc)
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
        sys.exit(f"파지 중단: {exc}")
