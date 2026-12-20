"""ROS-side gate and feedback-paced motion for the opt-in picking session."""
import math
import time

import pose_cycle as cycle
import ruler
from robot_io import JOINTS, _numbers
from fix6_motion import advance, interpolate, HOLD_AT, STALL_S
from elbow_correction import ELBOW, TICK, SETTLE_TOLERANCE

DT = cycle.PERIOD
DWELL = {"READY": 10, "PREGRASP": 40, "CLOSE": 16, "LIFT": 16, "CARRY": 16, "HOME": 16,
         "PLACE": 16, "RELEASE": 16}
SEQUENCES = {"approach": ("READY", "PREGRASP"), "close": ("CLOSE",), "carry": ("LIFT", "CARRY"),
             "place": ("PLACE",), "release": ("RELEASE",), "home": ("HOME",), "airborne": ("CARRY",)}
SHOULDER = 1
TRIM_TICKS = 16
UNWIND_ROWS = 12
JAW_STEP = 2*TICK
JAW_LEAD = .012
JAW_SLOW_FROM = 3*TICK
# In the verified empty part of the moving finger's stroke only. Six ticks
# per 50 ms stays below 50% of the .60 rad/s driver rate, including up to
# .005 rad of start variation. The total lead stays below settled tolerance.
FREE_STEP = 6*TICK
FREE_LEAD = 14*TICK
FREE_BUFFER = .025
HOLD_DRIFT = .012
# pick_bshbr14c, 25 mm cube. Encoder contact and the loaded servo
# command are different quantities. Neither is a force measurement.
GRASP_RAD = .253107
GRASP_BAND = 3*TICK
LOADED_COMMAND = .23200016943416732


def contact_candidate(measured, command):
    return (abs(measured-GRASP_RAD) <= GRASP_BAND and command >= LOADED_COMMAND-1e-9
            and 2*TICK <= measured-command <= SETTLE_TOLERANCE)


def check_load(field, measured, command):
    if "airborne_anchor_rad" in field:
        # stop() requested a measured-position hold. The old squeeze is
        # provenance only. No extra closing or opening on restart.
        anchor = field["airborne_anchor_rad"]
        if not (contact_candidate(field["measured_rad"], field["prior_command_rad"])
                and abs(anchor-GRASP_RAD) <= GRASP_BAND
                and field["command_rad"] == command == anchor
                and abs(measured-anchor) <= GRASP_BAND
                and abs(measured-field["measured_rad"]) <= GRASP_BAND):
            raise ValueError("공중 재개 집게각 또는 유지 명령 이탈")
        return
    if (not contact_candidate(field["measured_rad"], field["command_rad"])
            or abs(command-field["command_rad"]) > 1e-9
            or abs(measured-field["measured_rad"]) > HOLD_DRIFT
            or not 0. < measured-command <= SETTLE_TOLERANCE):
        raise ValueError("실측 파지각 또는 유지 명령 이탈. 운반 중단")


class LiftShoulder:
    """One encoder tick per fresh sample, at the screened LIFT endpoint only."""
    def __init__(self):
        self.ticks = 0
        self.stamp = None
        self.window = []
        self.initial = None

    def sample(self, measured, goal, stamp):
        if stamp == self.stamp:
            return
        self.stamp = stamp
        error = measured[SHOULDER]-goal[SHOULDER]
        others = max(abs(a-b) for i, (a,b) in enumerate(zip(measured, goal)) if i != SHOULDER)
        if error <= SETTLE_TOLERANCE or others > SETTLE_TOLERANCE:
            self.window.clear()
            return
        if self.ticks == 0:
            self.window = (self.window+[error])[-3:]
            if (len(self.window) < 3 or max(self.window)-min(self.window) > TICK+1e-9
                    or error > SETTLE_TOLERANCE+TRIM_TICKS*TICK):
                return
            self.initial = error
        if self.ticks >= TRIM_TICKS or error+(self.ticks+1)*TICK >= HOLD_AT:
            return
        if self.ticks >= 6 and self.initial-error < .9*TICK:
            return  # No measurable response. Do not drive farther.
        self.ticks += 1


def unwind(rows, correction):
    return [row[:SHOULDER]+[row[SHOULDER]-correction*(1-i/UNWIND_ROWS)]+row[SHOULDER+1:]
            for i, row in enumerate(rows[:UNWIND_ROWS], 1)]+rows[UNWIND_ROWS:]


def free_stroke_limit(screen):
    """Leave one full lead of space before the first possible contact."""
    return max(GRASP_RAD+FREE_BUFFER, screen.get("free_until_rad", math.inf)+FREE_BUFFER)


def compact_free_stroke(leg, screen, origin):
    """Keep the original checked endpoints and all of the near-contact steps."""
    dwell = DWELL["CLOSE"]
    rows = leg["commands"][:-dwell]
    limit = free_stroke_limit(screen)
    previous, kept = origin, []
    for i, row in enumerate(rows):
        if i+1 < len(rows) and rows[i+1][-1] >= limit and previous[-1]-rows[i+1][-1] <= FREE_STEP+1e-9:
            continue
        kept.append(row)
        previous = row
    leg["commands"] = kept+leg["commands"][-dwell:]


def validate(plan, operation, actual, robot, profile):
    """Recheck every command independently of the policy process before arming."""
    start = list(_numbers(plan["start"], 6, "start"))
    if start != list(actual) or [x["name"] for x in plan["legs"]] != list(SEQUENCES[operation]):
        raise ValueError("실측 출발 또는 요청 구간 불일치")
    low, high = plan["low"], plan["high"]
    ruler.posture(start, low, high)
    if operation == "approach":
        cycle.check_start(start, low, high, departure_home=plan["home"])
    screen = plan["screen"]
    if operation == "home":
        cycle.check_start(start, low, high, departure_home=None)
        if (screen.get("empty") is not True or screen["floor_mm"] < 19.
                or plan["duration_s"]+2 >= cycle.direct.TRIAL_SECONDS
                or abs(start[-1]-.55) > SETTLE_TOLERANCE):
            raise ValueError("빈 판 측정 전용 HOME 조건 불일치")
        expected = cycle.reference(plan["home"], low, high, "HOME", max(.55, start[-1]))
        if plan["legs"][0]["goal"] != expected:
            raise ValueError("기록한 HOME과 복귀 목표 불일치")
        trim = expected.copy()
        trim[ELBOW] -= cycle.HOME_BIAS+cycle.HOME_EXTRA_TICKS*TICK
        robot.validate_target(trim)
        ruler.posture(trim, low, high)
    if not (math.isfinite(screen["floor_mm"]) and screen["floor_mm"] >= 5.
            and math.isfinite(screen["effective_floor_mm"]) and screen["effective_floor_mm"] >= 5.
            and screen["held_model"] is (operation in ("carry", "airborne", "place"))):
        raise ValueError("작업판 여유 또는 물체 보유 검사 실패")
    previous = list(_numbers(plan["origin"], 6, "origin"))
    field = plan.get("field_grip")
    if operation == "airborne" and (not field or "airborne_anchor_rad" not in field or previous != start
                                     or not plan["start_cube_gap_mm"] >= 15.):
        raise ValueError("공중 운반 출발 자세·파지·높이 불일치")
    if field is not None:
        if operation not in ("carry", "airborne", "place", "release"):
            raise ValueError("파지 보정 구간 불일치")
        check_load(field, start[-1], previous[-1])
    if operation == "close":
        cycle.near(start, previous, HOLD_AT, "닫기 전 명령")
        if abs(start[-1]-.55) > SETTLE_TOLERANCE or previous[-1] != start[-1]:
            raise ValueError("닫기 전 열림 확인 실패")
        if not 0. < screen["free_until_rad"] <= start[-1]:
            raise ValueError("그리퍼 자유 구간 확인 실패")
    elif operation in ("carry", "airborne", "place", "release"):
        for i, (a, b) in enumerate(zip(start, previous)):
            if i == 5 and field is not None:
                continue  # check_load already verified the measured preload.
            cap = HOLD_DRIFT if i == 5 else .065 if i == ELBOW else SETTLE_TOLERANCE
            if abs(a-b) > cap:
                raise ValueError(f"{JOINTS[i]} 유지 이탈")
    elif previous != start:
        raise ValueError("경로 시작각 불일치")
    speeds = [profile["max_vel_rad_s"][name] for name in JOINTS]
    if speeds != [.35, .35, .35, .45, .55, .60]:
        raise ValueError("baseline 속도 불일치")
    count = 0
    if any("shoulder_trim_rad" in leg or "trim_unwind_rows" in leg for leg in plan["legs"]):
        if (operation != "carry" or plan["legs"][0].get("shoulder_trim_rad") != TRIM_TICKS*TICK
                or plan["legs"][1].get("trim_unwind_rows") != UNWIND_ROWS):
            raise ValueError("인양 어깨 보정 경로 불일치")
        end = plan["legs"][0]["commands"][-1].copy()
        end[SHOULDER] -= TRIM_TICKS*TICK
        robot.validate_target(end)
        ruler.posture(end, low, high)
        for row in unwind(plan["legs"][1]["commands"][:UNWIND_ROWS], TRIM_TICKS*TICK):
            robot.validate_target(row)
            ruler.posture(row, low, high)
            if abs(row[SHOULDER]-end[SHOULDER]) > speeds[SHOULDER]*.50*DT+1e-9:
                raise ValueError("어깨 보정 해제 속도 초과")
            end = row
    for leg in plan["legs"]:
        name, rows = leg["name"], leg["commands"]
        goal = list(_numbers(leg["goal"], 6, "goal"))
        robot.validate_target(goal)
        ruler.posture(goal, low, high)
        dwell = DWELL[name]
        if len(rows) <= dwell or rows[-dwell-1:] != [rows[-1]]*(dwell+1):
            raise ValueError(f"{name} 정착 명령 누락")
        if name == "CLOSE":
            if (goal[:5] != start[:5] or not LOADED_COMMAND-1e-9 <= goal[-1] < start[-1]
                    or rows[-1][-1] != goal[-1]):
                raise ValueError("닫기 목표 불일치")
        elif name == "RELEASE":
            if goal[:5] != start[:5] or goal[-1] != .55 or rows[-1][-1] != goal[-1]:
                raise ValueError("놓기 목표 불일치")
        else:
            end = goal.copy()
            if field is not None:
                if abs(goal[-1]-start[-1]) > 1e-9:
                    raise ValueError("운반 중 공칭 집게 자세 불일치")
                end[-1] = field["command_rad"]
            if name not in ("CARRY", "PLACE"):
                end[ELBOW] -= cycle.HOME_BIAS if name == "HOME" else cycle.BIAS
            cycle.near(rows[-1], end, 1e-9, name+" 끝점")
        if name == "PREGRASP":
            if not 0 <= plan["slow_from"] < len(rows)-dwell:
                raise ValueError("종단 감속 구간 없음")
            for option in cycle.hover_options(goal, rows[-1]):
                robot.validate_target(option)
                ruler.posture(option, low, high)
        for i, row in enumerate(rows):
            q = list(_numbers(row, 6, "pick command"))
            robot.validate_target(q)
            ruler.posture(q, low, high)
            if abs(q[4]-start[4]) >= math.pi/2:
                raise ValueError("손목 회전 90도 이상")
            fraction = .30 if name == "LIFT" else .50
            if name == "PLACE" or (name == "PREGRASP" and i >= plan["slow_from"]):
                fraction = .20
            for j, (v, old) in enumerate(zip(q, previous)):
                cap = min(robot.joints[j][-1], speeds[j]*fraction*DT)
                if abs(v-old) > cap+1e-9:
                    raise ValueError(f"{name} {JOINTS[j]} 속도 한계 초과")
            if operation in ("approach", "home"):
                opened = max(.55, start[-1])
                if (q[-1] < previous[-1]-1e-9 or q[-1] > opened+1e-9
                        or abs(goal[-1]-opened) > 1e-9):
                    raise ValueError("접근 중 그리퍼 명령 불일치")
            elif operation == "close":
                step = FREE_STEP if q[-1] >= free_stroke_limit(screen) else JAW_STEP
                if q[:5] != previous[:5] or not -1e-9 <= previous[-1]-q[-1] <= step+1e-9:
                    raise ValueError("닫는 중 팔 이동 또는 닫기 스텝 초과")
            elif operation == "release":
                if q[:5] != previous[:5] or not -1e-9 <= q[-1]-previous[-1] <= JAW_STEP+1e-9:
                    raise ValueError("놓는 중 팔 이동 또는 열기 스텝 초과")
            elif abs(q[-1]-plan["origin"][-1]) > 1e-9:
                raise ValueError("운반 중 집게 목표 변경")
            previous = q
        count += len(rows)
    if count*DT+cycle.HANDOFF_S >= 60. or abs(plan["duration_s"]-count*DT) > 1e-8:
        raise ValueError("구간 시간 초과 또는 주기 불일치")


def run(robot, plan, check, record):
    """One approved motion only. Never return, open or advance on failure."""
    start = plan["start"]
    deadline = time.monotonic()+60.
    state = dict(stage="START", phase="approval", joints_rad=start, last_sent_rad=None)
    try:
        check()
        cycle.direct.validate_start_unchanged(start, ruler.session.fresh_start(robot, deadline))
        actual = robot.arm(checked_start=start, deadline=deadline)
        cycle.direct.validate_start_unchanged(start, actual)
        record("armed", joints_rad=actual)
        goal = _stream(robot, plan, check, record, deadline, state)
        state["phase"] = "hold"
        check()
        ack = robot.hold_settled(goal, deadline)
        if plan.get("contact_stop"):
            print("실측 접촉각 근처에서 정지. 추가 닫기 없이 파지 상태를 확인합니다.", flush=True)
        elif plan.get("close_limited"):
            print(f"파지 실패. {plan['close_limited']}. 인양하지 않습니다.", flush=True)
        if not cycle.direct.observe_after_hold(robot, goal, deadline, record):
            raise RuntimeError("정착 후 유지 실패")
        q = ruler.session.fresh_start(robot, deadline)
        cycle.near(q, goal, SETTLE_TOLERANCE, "유지")
        if plan.get("field_grip") and state["stage"] in ("CARRY", "PLACE"):
            check_load(plan["field_grip"], q[-1], state["last_sent_rad"][-1])
        check()
        robot.finish_settled_hold()
        record("stopped", stage=state["stage"], joints_rad=q, hold=ack,
               feedback_stamp_ns=robot.feedback_stamp(), motion_s=60.-(deadline-time.monotonic()))
        return q, state["last_sent_rad"]
    except BaseException as exc:
        try:
            robot.stop()
        except Exception as stop_error:
            state["stop_error"] = str(stop_error)
        cycle.log_abort(record, "pick_interrupted", exc, **state)
        raise


def rearm_hold(robot, anchor, check, record):
    """Establish a stationary hold only. No squeeze, lifting or trajectory replay."""
    deadline = time.monotonic()+5.
    try:
        check()
        cycle.direct.validate_start_unchanged(anchor, ruler.session.fresh_start(robot, deadline))
        actual = robot.arm(checked_start=anchor, deadline=deadline)
        cycle.direct.validate_start_unchanged(anchor, actual)
        def guard(q, stamp):
            check()
            cycle.direct.validate_start_unchanged(anchor, q)
            if not stamp or not 0 <= robot.feedback_age() <= robot.max_age:
                raise RuntimeError("재인가 피드백 확인 실패")
        due = time.monotonic()
        for _ in range(8):
            cycle.direct.wait_until(due, deadline)
            robot.send(anchor, before_publish=guard)
            now = time.monotonic()
            if now >= due+DT:
                raise TimeoutError("재인가 정지 명령 지연")
            due = now+DT
        ack = robot.hold_settled(anchor, deadline)
        if not cycle.direct.observe_after_hold(robot, anchor, deadline, record):
            raise RuntimeError("재인가 자세 불안정")
        cycle.direct.validate_start_unchanged(anchor, ruler.session.fresh_start(robot, deadline))
        check()
        robot.finish_settled_hold()
        record("manual_rearmed", hold=ack, joints_rad=anchor)
    except BaseException:
        robot.stop()
        raise


def _stream(robot, plan, check, record, deadline, state):
    prev = plan["origin"]
    shoulder = None
    due, stamp, pace_stamp = time.monotonic(), None, None
    later = sum(len(x["commands"]) for x in plan["legs"])
    for leg in plan["legs"]:
        name, goal, rows = leg["name"], leg["goal"].copy(), leg["commands"]
        if name == "LIFT" and leg.get("shoulder_trim_rad"):
            shoulder = LiftShoulder()
        if name == "CARRY" and shoulder and shoulder.ticks:
            rows = unwind(rows, shoulder.ticks*TICK)
            record("shoulder_unwind", ticks=shoulder.ticks, rows=UNWIND_ROWS)
        dwell = DWELL[name]
        later -= len(rows)
        path = [prev, *rows[:-dwell]]
        end = len(path)-1
        state.update(stage=name, phase="stage", goal_rad=goal, progress=0., total_steps=end)
        record("stage", name=name, goal_rad=goal, total_steps=end)
        print(name, flush=True)
        trim = cycle.HoverTrim(goal, rows[-1]) if name == "PREGRASP" else None
        progress, settled, slowed = 0., 0, 0
        aligned = False
        stalled = None
        carrying = name in ("LIFT", "CARRY", "PLACE")
        closing = name == "CLOSE"
        free_end = free_stroke_limit(plan.get("screen", {})) if closing else math.inf
        jaw_wait_since = None
        jaw_progress_rad = math.inf
        baseline = state["joints_rad"][ELBOW] if carrying or closing or name == "RELEASE" else plan["start"][ELBOW]

        def feedback(q, tick, source):
            nonlocal stamp
            state.update(joints_rad=list(q), feedback_stamp_ns=tick, sample_source=source)
            if (type(tick) is not int or tick <= 0 or (stamp is not None and tick < stamp)
                    or not 0 <= robot.feedback_age() <= robot.max_age):
                raise RuntimeError("관절 피드백 시각 오류")
            stamp = tick
            ruler.posture(q, plan["low"], plan["high"])
            if carrying:
                cycle.check_elbow_rise("HOME", q[ELBOW], baseline, prev[ELBOW]+cycle.BIAS)
                if plan.get("field_grip"):
                    check_load(plan["field_grip"], q[-1], prev[-1])
                if abs(q[-1]-plan["start"][-1]) > HOLD_DRIFT:
                    raise RuntimeError("운반 중 집게 각도 변화. 이탈 가능성")
            else:
                cycle.check_elbow_rise("READY", q[ELBOW], baseline, prev[ELBOW])
            if name == "PREGRASP" and abs(q[-1]-goal[-1]) > SETTLE_TOLERANCE:
                raise RuntimeError("접근 중 집게 열림 이탈")
            if closing or name == "RELEASE":
                cycle.near(q[:5], plan["start"][:5], HOLD_DRIFT, "집게 구동 중 팔 위치", names=JOINTS[:5])

        while progress < end or dwell:
            state.update(phase="wait", dwell_left=dwell, progress=progress)
            cycle.direct.wait_until(due, deadline)
            last_tick = stamp
            q = robot.read(timeout=0.)
            tick = robot.feedback_stamp()
            feedback(q, tick, "selection")
            moving = progress < end
            changed = False
            if moving:
                ahead = interpolate(path, min(end, progress+1.))
                upcoming, fraction = (progress, 0.) if tick == pace_stamp else advance(path, progress, q)
                # Cross into the slow final descent only on live agreement
                # with the screened approach. Apply the same stall timeout.
                if name == "PREGRASP" and not aligned and upcoming > plan["slow_from"]:
                    nominal = list(prev)
                    nominal[ELBOW] += cycle.BIAS
                    if tick != pace_stamp and max(abs(a-b) for a,b in zip(q, nominal)) <= SETTLE_TOLERANCE:
                        aligned = True
                        record("slow_entry", joints_rad=q, reference_rad=nominal, feedback_stamp_ns=tick)
                    else:
                        upcoming, fraction = progress, 0.
                path_fraction = fraction
                if closing:
                    # Do not creep asymptotically toward a sub-encoder residual.
                    # Wait for feedback at the free/slow boundary if still lagging.
                    lead = q[-1]-prev[-1]
                    # Within one linear segment the tick budget is exact, even
                    # at the changeover from long steps to short steps.
                    next_row = min(end, int(progress)+1)
                    wide = path[next_row][-1] >= free_end
                    budget = FREE_LEAD if wide else JAW_LEAD
                    if lead > (FREE_LEAD if prev[-1] >= free_end else JAW_LEAD)+TICK:
                        raise RuntimeError("닫기 추종 한계 초과. 추가 닫기 중단")
                    step = prev[-1]-path[next_row][-1]
                    available = max(0, math.floor((budget-lead)/TICK+1e-9))
                    if lead >= (8*TICK if wide else JAW_SLOW_FROM):
                        available = min(available, 2 if wide else 1)
                    pace = min(1., available*TICK/step) if step > 1e-12 else 1.
                    upcoming = min(upcoming, progress+(next_row-progress)*pace)
                    fraction = upcoming-progress
                    now = time.monotonic()
                    if pace < 1. and jaw_wait_since is None:
                        jaw_wait_since, jaw_progress_rad = now, q[-1]
                        record("close_slowed", measured_rad=q[-1], last_rad=prev[-1], progress=progress)
                    if jaw_wait_since is not None and q[-1] <= jaw_progress_rad-.9*TICK:
                        if pace == 1.:
                            jaw_wait_since = None
                            record("close_resumed", measured_rad=q[-1], progress=progress)
                        else:
                            jaw_wait_since, jaw_progress_rad = now, q[-1]
                    if jaw_wait_since is not None and now-jaw_wait_since+DT >= STALL_S:
                        moved = plan["start"][-1]-q[-1]
                        reason = (f"집게 정체 (변화 {moved:.5f} rad, 명령 {prev[-1]:.5f}, "
                                  f"실측 {q[-1]:.5f}). 추가 닫기 중단")
                        candidate = contact_candidate(q[-1], prev[-1])
                        if candidate:
                            plan["contact_stop"] = True
                            reason = "실측 접촉각 부근 정체. 육안 확인 필요"
                        else:
                            plan["close_limited"] = reason
                        record("contact_stop" if candidate else "close_limited",
                               reason=reason, measured_rad=q[-1], last_rad=prev[-1],
                               progress=progress, waited_s=now-jaw_wait_since+DT)
                        path = [prev]
                        end = progress = upcoming = 0
                        goal[-1] = prev[-1]
                        fraction, moving, changed = 1., False, True
                cmd = interpolate(path, upcoming)
            else:
                cmd, upcoming, fraction = path[-1], progress, 1.
                if name == "LIFT" and shoulder:
                    before = shoulder.ticks
                    shoulder.sample(q, goal, tick)
                    cmd = cmd.copy()
                    cmd[SHOULDER] -= shoulder.ticks*TICK
                    changed = before != shoulder.ticks
                    if changed:
                        dwell = max(dwell, 6)
                        record("shoulder_trim", ticks=shoulder.ticks, command_rad=cmd, joints_rad=q)
                if trim:
                    old = trim.ticks
                    cmd = trim.apply(q, tick, dwell)
                    changed = old != trim.ticks
                    if abs(cmd[ELBOW]-prev[ELBOW]) > TICK+1e-9:
                        raise RuntimeError("종단 보정 속도 초과")
            if changed:
                settled = 0
            pace_stamp = tick
            if moving and path_fraction < .05:
                stalled = time.monotonic() if stalled is None else stalled
                if time.monotonic()-stalled+DT >= STALL_S:
                    raise TimeoutError("팔꿈치 추종 정체")
            else:
                stalled = None
            after = dwell if moving else dwell-1
            limit = deadline-(later+math.ceil(end-upcoming)+after)*DT-cycle.HANDOFF_S
            state.update(command_rad=cmd, phase="move" if moving else "settle",
                         selection_stamp_ns=tick, fraction=fraction)

            def guard(current, current_tick):
                nonlocal settled
                feedback(current, current_tick, "before_publish")
                check()
                if abs(cmd[ELBOW]-current[ELBOW]) >= HOLD_AT:
                    raise RuntimeError("팔꿈치 추종 한계 초과")
                if carrying and abs(cmd[SHOULDER]-current[SHOULDER]) >= HOLD_AT:
                    raise RuntimeError("어깨 추종 한계 초과")
                if closing and progress == 0 and moving and cmd[-1] > current[-1]+1e-9:
                    raise RuntimeError("실측 집게가 이미 첫 명령보다 닫혀 있습니다. 재벌림 방지")
                if closing and current[-1]-cmd[-1] > (FREE_LEAD if cmd[-1] >= free_end else JAW_LEAD)+TICK:
                    raise RuntimeError("닫기 추종 편차 초과. 추가 닫기 중단")
                if name == "RELEASE" and cmd[-1]-current[-1] > SETTLE_TOLERANCE:
                    raise RuntimeError("열기 추종 편차 초과")
                if not moving and not changed and current_tick != last_tick:
                    ok = max(abs(x-y) for x,y in zip(current, goal)) <= SETTLE_TOLERANCE
                    settled = settled+1 if ok else 0
                if time.monotonic() >= min(due+DT, limit):
                    raise TimeoutError("명령 주기 또는 남은 시간 초과")

            if abs(cmd[ELBOW]-q[ELBOW]) >= HOLD_AT:
                raise RuntimeError("팔꿈치 추종 한계 초과")
            robot.send(cmd, before_publish=guard)
            sent = time.monotonic()
            state.update(last_sent_rad=cmd, phase="sent", progress=upcoming)
            if sent >= min(due+DT, limit):
                raise TimeoutError("명령 전송 지연")
            if moving and fraction < 1.:
                slowed += 1
                if not closing:
                    record("fix6_pace", stage=name, fraction=fraction, progress=upcoming,
                           ahead_error_rad=ahead[ELBOW]-q[ELBOW], feedback_stamp_ns=tick)
            if trim and changed:
                record("pregrasp_trim", ticks=trim.ticks, command_rad=cmd, joints_rad=q)
            record("sent", stage=name, command_rad=cmd, joints_rad=state["joints_rad"],
                   feedback_stamp_ns=stamp, selection_stamp_ns=tick, sent_monotonic_s=sent)
            prev, progress, dwell, due = cmd, upcoming, after, sent+DT
        if settled < 3:
            errors = [a-b for a,b in zip(state["joints_rad"], goal)]
            j = max(range(6), key=lambda i: abs(errors[i]))
            raise RuntimeError(f"{name} 정착 실패. 연속 {settled}/3, {JOINTS[j]} {errors[j]:+.6f} rad")
        q = robot.read(timeout=0.)
        feedback(q, robot.feedback_stamp(), "arrived")
        cycle.near(q, goal, SETTLE_TOLERANCE, name)
        record("arrived", name=name, joints_rad=q, slowed_ticks=slowed, command_rad=prev)
    return goal
