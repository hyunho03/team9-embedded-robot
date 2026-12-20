"""Execute checked open-jaw legs from an acknowledged stationary hold."""
import math
import time

from elbow_correction import MAX_TRIM
from fix6_motion import HOLD_AT, SLOW_FROM, STALL_S, advance, interpolate
import pick_motion as motion
import pose_cycle as cycle
import ruler
from robot_io import JOINTS, _numbers


RETURN_STAGES = ("RETREAT", "BACK_READY")
READY_ONLY = ("BACK_READY",)
HOME_ONLY = ("HOME",)
HOME_STAGES = ("RETREAT", "HOME")
RETURN_NAMES = ("RETREAT", "BACK_READY", "HOME")
APPROACH_STAGES = ("PREGRASP",)
RETURN_DWELL = 16
TIME_LIMIT = 60.
TRIM_AXES = (motion.SHOULDER, cycle.ELBOW)
TRIM_TICKS = motion.TRIM_TICKS
LEAD_TICKS = 6
RETURN_STEP = .20 * .35 * cycle.PERIOD


def lead_command(nominal, ticks):
    """Negative lift/flex offsets are allowed only on the screened rising prefix."""
    command = list(nominal)
    for axis, count in zip(TRIM_AXES, ticks, strict=True):
        command[axis] -= count*cycle.TICK
    return command


class DepartureControl:
    """Track the rising prefix on fresh feedback, then fade the two offsets."""

    def __init__(self, length):
        self.length = length
        self.ticks = [0, 0]
        self.clear = False
        self.last = None

    def observe(self, measured, cleared):
        if self.last != list(measured):
            self.last = list(measured)
            self.clear = cleared(self.last)

    def step(self, path, progress, q, fresh):
        # No interpolation during the short checked encoder-grid segment.
        index = int(progress)
        if not fresh:
            return index
        if index >= self.length:
            if not self.clear:
                if index > self.length:
                    raise RuntimeError("복귀 이탈 보정 해제 중 큐브 여유 감소")
                return index
            self.ticks = [max(0, n-1) for n in self.ticks]
            return index+1
        lag = [(q[i]-path[index][i])/cycle.TICK for i in TRIM_AXES]
        # Hold the nominal wrist step while either lifting axis is lagging.
        # The offset is relative to the planned row, never to the last trim.
        pause = max(lag) > 4.
        for j, error in enumerate(lag):
            if index == 0:
                # Begin with one tick of support instead of re-sending the
                # gravity-loaded measured pose as a stationary servo target.
                self.ticks[j] = int(error >= -.5)
            elif error >= 1.5:
                self.ticks[j] = min(LEAD_TICKS, self.ticks[j]+1)
        return index if pause else index+1


def trim_directions(stage):
    # During withdrawal, only correct lag that opposes lifting. READY is
    # well away from the cube and may be approached from either direction.
    signs = (-1, 0, 1) if stage == "BACK_READY" else (-1, 0)
    return [(s, e) for s in signs for e in signs if s or e]


def shifted(q, direction, ticks):
    result = list(q)
    for axis, sign in zip(TRIM_AXES, direction):
        result[axis] += sign*ticks*cycle.TICK
    return result


def blend_back(origin, rows, direction, ticks):
    """Fade a RETREAT correction at one tick per step while starting BACK_READY."""
    if not ticks:
        return rows
    # Half-speed first eight segments leave room for the encoder adjustment.
    n = TRIM_TICKS // 2
    head = [origin, *rows[:n]]
    return [shifted(interpolate(head, i/2), direction, max(0, ticks-i))
            for i in range(1, 2*n+1)] + rows[n:]


def check_ready_hold(start, origin, ready):
    """Only the two screened feedback trims can differ from the READY reference."""
    cycle.near(start[:5], ready[:5], motion.SETTLE_TOLERANCE, "READY 실측", names=JOINTS[:5])
    for i, (held, target) in enumerate(zip(origin[:5], ready[:5])):
        ticks = (held-target)/cycle.TICK
        if (abs(ticks-round(ticks)) > 1e-7 or
                abs(round(ticks)) > (TRIM_TICKS if i in TRIM_AXES else 0)):
            raise ValueError(f"READY 유지 보정 범위 초과 {JOINTS[i]}")


class ReturnTrim:
    """One stable residual per leg. Never integrate error on a stalled axis."""

    def __init__(self, stage, goal):
        self.stage, self.goal = stage, goal
        self.direction = (0, 0)
        self.ticks, self.stamp = 0, None
        self.window = []
        self.initial = None
        self.done = False

    def update(self, q, stamp):
        if self.done or stamp == self.stamp:
            return False
        self.stamp = stamp
        tol = cycle.HOME_TOL if self.stage == "HOME" else motion.SETTLE_TOLERANCE
        errors = [a-b for a, b in zip(q, self.goal)]
        if any(abs(e) > tol for i, e in enumerate(errors) if i not in TRIM_AXES):
            self.window.clear()
            return False
        pair = [errors[i] for i in TRIM_AXES]
        if not self.ticks:
            self.window = (self.window+[pair])[-3:]
            if len(self.window) < 3 or any(max(col)-min(col) > cycle.TICK+1e-9
                                         for col in zip(*self.window)):
                return False
            direction = tuple(-1 if e > tol else 1 if e < -tol else 0 for e in pair)
            if direction not in trim_directions(self.stage):
                return False
            self.initial, self.direction = pair, direction
        if max(map(abs, pair)) <= tol or self.ticks >= TRIM_TICKS:
            self.done = True
            return False
        for err, initial, sign in zip(pair, self.initial, self.direction):
            if not sign:
                continue
            lag = -sign*err
            if (lag <= 0 or lag > abs(initial)+2*cycle.TICK
                    or lag+(self.ticks+1)*cycle.TICK >= HOLD_AT
                    or self.ticks >= 6 and abs(initial)-lag < .9*cycle.TICK):
                self.done = True
                return False
        self.ticks += 1
        return True


def require_open(q):
    if not .55 - motion.HOLD_DRIFT <= q[-1] <= .55 + cycle.TICK:
        raise ValueError("열린 집게 정착을 확인할 수 없습니다")


def validate(plan, actual, prior_hold, robot, profile):
    """Independently bound the payload before allowing a motion session."""
    start = list(_numbers(actual, 6, "start"))
    origin = list(_numbers(prior_hold, 6, "prior hold"))
    names = tuple(leg["name"] for leg in plan["legs"])
    if (plan["start"] != start or plan["origin"] != origin
            or names not in (RETURN_STAGES, READY_ONLY, HOME_STAGES, HOME_ONLY, APPROACH_STAGES)):
        raise ValueError("유지 자세 또는 열린 집게 이동 구간 불일치")
    is_return = names != APPROACH_STAGES
    require_open(start)
    if not .55 <= origin[-1] <= .55+cycle.TICK:
        raise ValueError("유지 명령의 집게가 열려 있지 않습니다")
    if names in (READY_ONLY, HOME_ONLY):
        if origin[:5] != start[:5] or origin[-1] != max(.55, start[-1]) or plan["rise_mm"] != 0.:
            raise ValueError("단독 복귀는 현재 실측과 열린 집게에서만 가능합니다")
    elif is_return:
        for index, name in enumerate(JOINTS):
            cap = min(HOLD_AT, motion.SETTLE_TOLERANCE+MAX_TRIM) if index == cycle.ELBOW else motion.SETTLE_TOLERANCE
            if abs(start[index]-origin[index]) > min(cap, robot.joints[index][-1]):
                raise ValueError(f"후퇴 전 실측과 유지 명령 불일치 {name}")
        if not 30. <= plan["rise_mm"] <= 58.:
            raise ValueError("수직 후퇴 상승량 범위 초과")
    else:
        check_ready_hold(start, origin, plan["ready"])
    screen = plan["screen"]
    if (screen.get("held_model") is not False
            or not 5. <= screen["effective_floor_mm"] < math.inf):
        raise ValueError("작업판 여유 또는 물체 보유 검사 실패")
    speeds = [profile["max_vel_rad_s"][name] for name in JOINTS]
    if speeds != [.35, .35, .35, .45, .55, .60]:
        raise ValueError("baseline 속도 불일치")
    limits = plan["low"], plan["high"]

    def check_target(q):
        ruler.posture(q, *limits)
        robot.validate_target(q)
        if q[-1] != origin[-1] or abs(q[4]-start[4]) >= math.pi/2:
            raise ValueError("이동 중 집게각 또는 손목 회전 한계 위반")

    ruler.posture(start, *limits)
    robot.validate_target(start)
    check_target(origin)
    previous, count = origin, 0
    for leg in plan["legs"]:
        name, rows = leg["name"], leg["commands"]
        goal = list(_numbers(leg["goal"], 6, "goal"))
        if "start_command" in leg and leg["start_command"] != previous:
            raise ValueError(f"{name} 시작 명령 불일치")
        check_target(goal)
        dwell = RETURN_DWELL if is_return else motion.DWELL[name]
        if len(rows) <= dwell or rows[-dwell-1:] != [rows[-1]]*(dwell+1):
            raise ValueError(f"{name} 정착 명령 누락")
        lead = leg.get("lead_rows", 0)
        if lead or screen.get("departure_rows"):
            if (names not in (READY_ONLY, HOME_ONLY) or type(lead) is not int
                    or not 0 < screen["departure_rows"] <= lead <= 30
                    or screen.get("lead_ticks") != LEAD_TICKS
                    or lead+LEAD_TICKS >= len(rows)-dwell):
                raise ValueError("복귀 초기 상승 구간 또는 보정 검사 불일치")
            last = origin
            for k, row in enumerate(rows[:lead+LEAD_TICKS], 1):
                check_target(lead_command(row, [LEAD_TICKS]*2))
                if any(abs(row[i]-last[i])+cycle.TICK > RETURN_STEP+1e-9
                       or (k <= lead and row[i] >= last[i]) for i in TRIM_AXES):
                    raise ValueError("복귀 초기 상승 방향 또는 보정 속도 여유 부족")
                last = row
        end = goal.copy()
        slow_from = 0
        if is_return:
            if screen.get("return_trim_ticks") != TRIM_TICKS:
                raise ValueError("복귀 보정 경로 검사 누락")
            for direction in trim_directions(name):
                check_target(shifted(goal, direction, TRIM_TICKS))
        if name == "BACK_READY":
            cycle.near(goal[:5], plan["ready"][:5], 1e-9, "복귀 READY 목표", names=JOINTS[:5])
        elif name == "HOME":
            cycle.near(goal[:5], plan["home"][:5], 1e-9, "복귀 HOME 목표", names=JOINTS[:5])
        elif name == "PREGRASP":
            slow_from = plan["slow_from"]
            if type(slow_from) is not int or not 0 <= slow_from < len(rows)-dwell:
                raise ValueError("종단 감속 구간 없음")
            end[cycle.ELBOW] -= cycle.BIAS
            for option in cycle.hover_options(goal, rows[-1]):
                check_target(option)
        cycle.near(rows[-1], end, 1e-9, f"{name} 끝점")
        for index, row in enumerate(rows):
            q = list(_numbers(row, 6, "trajectory command"))
            check_target(q)
            fraction = .20 if is_return or index >= slow_from else .50
            for joint, speed, value, old, limits_row in zip(JOINTS, speeds, q, previous, robot.joints):
                if abs(value-old) > min(limits_row[-1], speed*fraction*cycle.PERIOD)+1e-9:
                    raise ValueError(f"{name} {joint} 속도 한계 초과")
            previous = q
        count += len(rows)
    total = count*cycle.PERIOD
    if total+cycle.HANDOFF_S >= TIME_LIMIT or abs(plan["duration_s"]-total) > 1e-8:
        raise ValueError("구간 시간 초과 또는 주기 불일치")


def _return_stream(robot, plan, check, record, deadline, state, cleared=None):
    """Withdraw vertically, settle, and then travel to READY at bounded speed."""
    previous = plan["origin"]
    due = time.monotonic() + (0. if cleared is not None else cycle.PERIOD)
    stamp, pace_stamp = None, None
    later = sum(len(leg["commands"]) for leg in plan["legs"])
    prior_trim = None
    lead = DepartureControl(plan["legs"][0]["lead_rows"]) if cleared is not None else None
    for leg in plan["legs"]:
        name, goal, rows = leg["name"], leg["goal"], leg["commands"]
        settle_tol = cycle.HOME_TOL if name == "HOME" else motion.SETTLE_TOLERANCE
        later -= len(rows)
        if prior_trim and prior_trim.ticks:
            rows = blend_back(leg["start_command"], rows, prior_trim.direction, prior_trim.ticks)
        trim = ReturnTrim(name, goal)
        dwell = RETURN_DWELL
        path = [previous, *rows[:-dwell]]
        end = len(path)-1
        progress, settled, stalled = 0., 0, None
        state.update(stage=name, phase="stage", goal_rad=goal, total_steps=end)
        record("stage", name=name, goal_rad=goal, total_steps=end)
        print(name, flush=True)

        def feedback(q, tick):
            nonlocal stamp
            state.update(joints_rad=list(q), feedback_stamp_ns=tick)
            if (type(tick) is not int or tick <= 0 or (stamp is not None and tick < stamp)
                    or not 0. <= robot.feedback_age() <= robot.max_age):
                raise RuntimeError("후퇴 피드백 시각 오류")
            stamp = tick
            ruler.posture(q, plan["low"], plan["high"])
            require_open(q)
            if name == "HOME":
                cycle.check_elbow_rise("HOME", q[cycle.ELBOW], plan["start"][cycle.ELBOW],
                                       max(previous[cycle.ELBOW], path[int(progress)][cycle.ELBOW]))

        while progress < end or dwell:
            state.update(phase="wait", progress=progress, dwell_left=dwell)
            cycle.direct.wait_until(due, deadline)
            last_tick = stamp
            q = robot.read(timeout=0.)
            feedback(q, robot.feedback_stamp())
            moving = progress < end
            changed = False
            leading = lead is not None and progress < lead.length+LEAD_TICKS
            if moving:
                if leading:
                    lead.observe(q, cleared)
                    upcoming = lead.step(path, progress, q, stamp != pace_stamp)
                    fraction = upcoming-progress
                    state["lead_ticks"] = lead.ticks.copy()
                else:
                    upcoming, fraction = (progress, 0.) if stamp == pace_stamp else advance(path, progress, q)
                    ahead = interpolate(path, min(end, progress+1.))
                    shoulder_gap = abs(ahead[motion.SHOULDER]-q[motion.SHOULDER])
                    fraction = min(fraction, max(0., (HOLD_AT-shoulder_gap)/(HOLD_AT-SLOW_FROM)))
                    upcoming = min(upcoming, progress+fraction)
                if fraction < .05:
                    stalled = time.monotonic() if stalled is None else stalled
                    if time.monotonic()-stalled+cycle.PERIOD >= STALL_S:
                        raise TimeoutError(f"{name} 어깨·팔꿈치 추종 정체")
                else:
                    stalled = None
            else:
                upcoming, fraction = progress, 1.
                changed = stamp != last_tick and trim.update(q, stamp)
                if changed:
                    settled = 0
                    dwell = max(dwell, 6)
            pace_stamp = stamp
            command = interpolate(path, upcoming) if moving else shifted(goal, trim.direction, trim.ticks)
            if leading:
                command = lead_command(command, lead.ticks)
            for i in TRIM_AXES:
                if abs(command[i]-previous[i]) > RETURN_STEP+1e-9:
                    raise RuntimeError(f"{name} 보정 속도 초과 {JOINTS[i]}")
            remaining = later + math.ceil(end-upcoming) + dwell-int(not moving)
            limit = min(due+cycle.PERIOD, deadline-remaining*cycle.PERIOD-cycle.HANDOFF_S)
            state.update(command_rad=command, phase="move" if moving else "settle")

            def guard(current, tick):
                nonlocal settled
                feedback(current, tick)
                check()
                if leading:
                    if not progress:
                        cycle.direct.validate_start_unchanged(plan["start"], current)
                    lead.observe(current, cleared)
                    if upcoming > lead.length and not lead.clear:
                        raise RuntimeError("복귀 초반 실측 큐브 여유 미확보")
                for index, joint in enumerate(JOINTS[:5]):
                    if name == "RETREAT":
                        tolerance = motion.HOLD_DRIFT if index in (0, 4) else HOLD_AT
                    elif index in TRIM_AXES:
                        tolerance = HOLD_AT
                    else:
                        # RobotIO applies the configured moving-axis limits.
                        continue
                    if abs(command[index]-current[index]) >= tolerance:
                        raise RuntimeError(f"{name} 추종 한계 초과 {joint}")
                if not moving and not changed and tick != last_tick:
                    ok = max(abs(a-b) for a, b in zip(current, goal)) <= settle_tol
                    settled = settled+1 if ok else 0
                if time.monotonic() >= limit:
                    raise TimeoutError(f"{name} 명령 주기 초과")

            robot.send(command, before_publish=guard)
            sent = time.monotonic()
            state.update(phase="sent", last_sent_rad=command)
            if sent >= limit:
                raise TimeoutError(f"{name} 전송 지연")
            if changed:
                record("return_trim", stage=name, direction=trim.direction, ticks=trim.ticks,
                       command_rad=command, joints_rad=state["joints_rad"])
            if leading and upcoming == lead.length+LEAD_TICKS:
                record("departure_clear", joints_rad=state["joints_rad"], feedback_stamp_ns=stamp)
            record("sent", stage=name, command_rad=command, joints_rad=state["joints_rad"],
                   feedback_stamp_ns=stamp, fraction=fraction, sent_monotonic_s=sent,
                   lead_ticks=lead.ticks if leading else None)
            previous, progress, due = command, upcoming, sent+cycle.PERIOD
            if not moving:
                dwell -= 1
        if settled < 3:
            detail = ", ".join(f"{joint} {a-b:+.6f}" for joint, a, b in zip(JOINTS, state["joints_rad"], goal)
                               if abs(a-b) > settle_tol)
            raise RuntimeError(f"{name} 정착 실패 {settled}/3, 보정 {trim.ticks}틱, {detail}")
        q = robot.read(timeout=0.)
        feedback(q, robot.feedback_stamp())
        cycle.near(q, goal, settle_tol, name)
        record("arrived", name=name, joints_rad=q, command_rad=previous)
        prior_trim = trim
    return goal


def run(robot, plan, check, record, *, cleared=None):
    """Resume from the prior target and finish with an acknowledged hold."""
    start, origin = plan["start"], plan["origin"]
    returning = plan["legs"][0]["name"] in RETURN_NAMES
    if bool(plan["screen"].get("departure_rows")) != (cleared is not None):
        raise ValueError("복귀 이탈 감시 설정 불일치")
    deadline = time.monotonic()+TIME_LIMIT
    state = dict(stage="START", phase="rearm", joints_rad=start, last_sent_rad=None)

    def verify_start(current):
        cycle.direct.validate_start_unchanged(start, current)
        require_open(current)

    def preserve_hold(current, stamp):
        check()
        verify_start(current)
        if type(stamp) is not int or stamp <= 0 or not 0. <= robot.feedback_age() <= robot.max_age:
            raise RuntimeError("유지 명령 재전송 전 피드백 확인 실패")

    try:
        check()
        verify_start(ruler.session.fresh_start(robot, deadline))
        actual = robot.arm(checked_start=start, deadline=deadline)
        verify_start(actual)
        record("armed", joints_rad=actual)
        if cleared is None:
            robot.send(origin, before_publish=preserve_hold)
            state["last_sent_rad"] = origin
            record("hold_reapplied", command_rad=origin, joints_rad=actual)
        if returning:
            goal = _return_stream(robot, plan, check, record, deadline, state, cleared)
        else:
            cycle.direct.wait_until(time.monotonic()+cycle.PERIOD, deadline)
            goal = motion._stream(robot, plan, check, record, deadline, state)
        state["phase"] = "hold"
        check()
        ack = robot.hold_settled(goal, deadline)
        if not cycle.direct.observe_after_hold(robot, goal, deadline, record):
            raise RuntimeError("정착 후 유지 실패")
        measured = ruler.session.fresh_start(robot, deadline)
        require_open(measured)
        tolerance = cycle.HOME_TOL if state["stage"] == "HOME" else motion.SETTLE_TOLERANCE
        cycle.near(measured, goal, tolerance, "유지")
        check()
        robot.finish_settled_hold()
        record("stopped", stage=state["stage"], joints_rad=measured, hold=ack,
               feedback_stamp_ns=robot.feedback_stamp(), motion_s=TIME_LIMIT-(deadline-time.monotonic()))
        return measured, state["last_sent_rad"]
    except BaseException as exc:
        try:
            robot.stop()
        except Exception as stop_error:
            state["stop_error"] = str(stop_error)
        cycle.log_abort(record, "random_motion_interrupted", exc, **state)
        raise
