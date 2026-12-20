"""ROS-side validation and feedback-paced vertical withdrawal of an open hand."""
import math
import time

import pick_motion as motion
import pose_cycle as cycle
import ruler
from fix6_motion import advance, interpolate, HOLD_AT, STALL_S
from robot_io import JOINTS, _numbers


def require_open(q, closed, command):
    """Never withdraw at a closed jaw angle or after movement of the arm."""
    cycle.near(q[:5], closed[:5], .005, "열기 중 팔 변위", names=JOINTS[:5])
    if (command[:5] != closed[:5] or command[-1] != .55
            or not .55-motion.HOLD_DRIFT <= q[-1] <= .55+cycle.TICK):
        raise ValueError("집게 열림 정착 실패. 수직 후퇴 금지")


def validate(plan, start, robot, profile, *, resume_open=False):
    if (plan["start"] != list(start) or len(plan["legs"]) != 1
            or plan["legs"][0]["name"] != "RETREAT"):
        raise ValueError("수직 후퇴 출발 자세 또는 구간 불일치")
    leg = plan["legs"][0]
    goal = list(_numbers(leg["goal"], 6, "retreat goal"))
    rows = leg["commands"]
    dwell = motion.DWELL["RELEASE"]
    duration = len(rows)*cycle.PERIOD
    screen = plan["screen"]
    if (not 30. <= plan["rise_mm"] <= 58. or not 5. <= screen["effective_floor_mm"] < math.inf
            or screen.get("held_model") is not False or not 0. < duration < 27.
            or abs(plan["duration_s"]-duration) > 1e-8 or len(rows) <= dwell
            or rows[-dwell-1:] != [rows[-1]]*(dwell+1)):
        raise ValueError("수직 후퇴 여유·상승량·시간 또는 정착 명령 불일치")
    cycle.near(rows[-1], goal, 1e-9, "수직 후퇴 끝점")
    previous = list(_numbers(plan["origin"], 6, "retreat origin"))
    jaw = start[-1] if resume_open else .55
    if resume_open and plan.get("outward_mm") != 0.:
        raise ValueError("후퇴 재개 중 별도 수평 이동 금지")
    if (not .55-motion.HOLD_DRIFT <= start[-1] <= .55+cycle.TICK
            or previous[:5] != list(start[:5]) or previous[-1] != jaw or goal[-1] != jaw
            or leg["start_command"] != previous):
        raise ValueError("수직 후퇴 시작 명령 또는 열림 불일치")
    speeds = [profile["max_vel_rad_s"][joint] for joint in JOINTS]
    if speeds != [.35, .35, .35, .45, .55, .6]:
        raise ValueError("baseline 속도 불일치")
    limits = plan["low"], plan["high"]
    for q in (start, previous, goal):
        ruler.posture(q, *limits)
        robot.validate_target(q)
    for row in rows:
        q = _numbers(row, 6, "retreat command")
        ruler.posture(q, *limits)
        robot.validate_target(q)
        if q[-1] != jaw or abs(q[4]-start[4]) >= math.pi/2:
            raise ValueError("후퇴 중 집게 명령 또는 손목 회전 오류")
        for j, speed in enumerate(speeds):
            if abs(q[j]-previous[j]) > min(robot.joints[j][-1], speed*.20*cycle.PERIOD)+1e-9:
                raise ValueError(f"후퇴 속도 한계 초과 {JOINTS[j]}")
        previous = q


def withdraw(robot, plan, check, record, *, resume_open=False):
    """Use fresh feedback on both command selection and publication."""
    start = plan["start"]
    leg = plan["legs"][0]
    goal = leg["goal"]
    dwell = motion.DWELL["RELEASE"]
    path = [plan["origin"], *leg["commands"][:-dwell]]
    total = len(path)-1
    deadline = time.monotonic()+cycle.direct.TRIAL_SECONDS
    state = dict(stage="RETREAT", joints_rad=start, phase="check", last_sent_rad=None)
    stamp = None

    def verify_origin(current):
        cycle.direct.validate_start_unchanged(start, current)
        # At this close range a single encoder tick can change the contact
        # result. Do not launch a checked path from another encoder position.
        if resume_open:
            cycle.near(current, start, cycle.TICK/2, "후퇴 계획 후 출발 자세 변화")

    def feedback(q, tick):
        nonlocal stamp
        state.update(joints_rad=list(q), feedback_stamp_ns=tick)
        if (type(tick) is not int or tick <= 0 or (stamp is not None and tick < stamp)
                or not 0. <= robot.feedback_age() <= robot.max_age):
            raise RuntimeError("후퇴 피드백 시각 오류")
        stamp = tick
        ruler.posture(q, plan["low"], plan["high"])
        if not .55-motion.HOLD_DRIFT <= q[-1] <= .55+cycle.TICK:
            raise RuntimeError("후퇴 중 집게 열림 이탈")

    try:
        check()
        verify_origin(ruler.session.fresh_start(robot, deadline))
        actual = robot.arm(checked_start=start, deadline=deadline)
        verify_origin(actual)
        feedback(actual, robot.feedback_stamp())
        record("armed", joints_rad=actual)
        record("stage", name="RETREAT", goal_rad=goal, total_steps=total)
        print("RETREAT", flush=True)
        progress, settled = 0., 0
        pace_stamp = stalled = None
        due = time.monotonic()
        while progress < total or dwell:
            state.update(progress=progress, dwell_left=dwell, phase="wait")
            cycle.direct.wait_until(due, deadline)
            last_tick = stamp
            q = robot.read(timeout=0.)
            feedback(q, robot.feedback_stamp())
            moving = progress < total
            if moving:
                upcoming, fraction = (progress, 0.) if stamp == pace_stamp else advance(path, progress, q)
                if fraction < .05:
                    if stalled is None:
                        stalled = time.monotonic()
                    if time.monotonic()-stalled+cycle.PERIOD >= STALL_S:
                        raise TimeoutError("수직 후퇴 팔꿈치 정체")
                else:
                    stalled = None
            else:
                upcoming, fraction = progress, 1.
            pace_stamp = stamp
            cmd = interpolate(path, upcoming)
            state.update(command_rad=cmd, phase="move" if moving else "settle")
            remaining = math.ceil(total-upcoming) + dwell - int(not moving)
            limit = min(due+cycle.PERIOD, deadline-remaining*cycle.PERIOD-cycle.HANDOFF_S)

            def guard(current, tick):
                nonlocal settled
                feedback(current, tick)
                if resume_open and state["last_sent_rad"] is None:
                    verify_origin(current)
                check()
                cycle.check_elbow_rise("HOME", current[cycle.ELBOW], start[cycle.ELBOW], cmd[cycle.ELBOW])
                for j in range(5):
                    if abs(cmd[j]-current[j]) >= (motion.HOLD_DRIFT if j in (0, 4) else HOLD_AT):
                        raise RuntimeError(f"수직 후퇴 추종 한계 초과 {JOINTS[j]}")
                if not moving and tick != last_tick:
                    ok = max(abs(a-b) for a,b in zip(current, goal)) <= cycle.SETTLE_TOLERANCE
                    settled = settled+1 if ok else 0
                if time.monotonic() >= limit:
                    raise TimeoutError("수직 후퇴 명령 주기 초과")

            robot.send(cmd, before_publish=guard)
            sent = time.monotonic()
            state.update(phase="sent", last_sent_rad=cmd)
            if sent >= limit:
                raise TimeoutError("수직 후퇴 전송 지연")
            record("sent", stage="RETREAT", command_rad=cmd, joints_rad=state["joints_rad"],
                   feedback_stamp_ns=stamp, fraction=fraction)
            progress, due = upcoming, sent+cycle.PERIOD
            if not moving:
                dwell -= 1
        if settled < 3:
            raise RuntimeError(f"수직 후퇴 정착 실패 {settled}/3. HOME 금지")
        check()
        state["phase"] = "hold"
        ack = robot.hold_settled(goal, deadline)
        if not cycle.direct.observe_after_hold(robot, goal, deadline, record):
            raise RuntimeError("수직 후퇴 유지 실패")
        q = ruler.session.fresh_start(robot, deadline)
        feedback(q, robot.feedback_stamp())
        cycle.near(q, goal, cycle.SETTLE_TOLERANCE, "수직 후퇴 유지")
        check()
        robot.finish_settled_hold()
        record("stopped", stage="RETREAT", joints_rad=q, hold=ack)
        return q
    except BaseException as exc:
        try:
            robot.stop()
        except Exception as stop_error:
            state["stop_error"] = str(stop_error)
        cycle.log_abort(record, "retreat_interrupted", exc, **state)
        raise
