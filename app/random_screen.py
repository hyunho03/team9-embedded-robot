"""Static geometry and driver reachability for open-jaw camera trials."""

import math

import numpy as np

from direct_plan import first_issue
from pick_clearance import Scene
import p2_alignment as alignment
import pose_cycle as cycle
import random_motion as motion


SEQUENCES = {("READY", "PREGRASP"), ("PREGRASP",), motion.RETURN_STAGES, motion.READY_ONLY,
             motion.HOME_ONLY, motion.HOME_STAGES}
MAX_SAMPLE_STEP = .004
MAX_DEPARTURE_S = 1.5
MAX_DEPARTURE_XY_M = .0035
MAX_FACE_ERROR_RAD = math.radians(3.)


def jaw_heading(engine, joints, cube):
    """Project the gripper's closing axis onto the board, modulo square symmetry."""
    _, normal, _ = engine.runner.actor.kinematics.forward(joints[:5])
    x, y = map(float, normal[:2])
    if not math.isfinite(x + y) or math.hypot(x, y) < 1e-6:
        raise ValueError("집게 축의 작업판 방향을 계산할 수 없습니다")
    yaw = math.atan2(y, x)
    error = math.remainder(yaw - cube[2], math.pi / 2)
    return dict(axis_board_deg=math.degrees(math.remainder(yaw + alignment.ANGLE_RAD, math.pi)),
                face_error_deg=math.degrees(error), wrist_roll_rad=float(joints[4]))


def align_pregrasp(engine, candidate, cube):
    """Reject a misaligned IK solution before the more expensive path screen."""
    goal = candidate["legs"][-1]["goal"]
    match = jaw_heading(engine, goal, cube)
    if abs(match["face_error_deg"]) > math.degrees(MAX_FACE_ERROR_RAD):
        raise ValueError(f"파지 직전 집게 축과 큐브 면 정렬 오차 {match['face_error_deg']:+.2f}°")
    candidate["jaw_heading"] = match


def _poses(rows):
    values = np.asarray(rows, dtype=float)
    if values.ndim != 2 or values.shape[1] != 6 or not len(values) or not np.isfinite(values).all():
        raise ValueError("열린 집게 경로의 6축 좌표 형식 불일치")
    return values


def _dense(path):
    """Eliminate identical dwell rows; subdivide only edges requiring it."""
    changes = np.diff(path, axis=0)
    largest = np.abs(changes).max(axis=1)
    parts = [path]
    for left, delta, size in zip(path[:-1], changes, largest):
        if size > MAX_SAMPLE_STEP:
            divisions = math.ceil(size / MAX_SAMPLE_STEP)
            parts.append(left + (np.arange(1, divisions) / divisions)[:, None] * delta)
    return np.vstack(parts)


def _geometry(path):
    dense = _dense(path)
    # A rounded command can traverse an edge that differs from rounding an
    # intermediate point of the continuous model trace.
    return dense, np.rint(dense / cycle.TICK) * cycle.TICK, _dense(np.rint(path / cycle.TICK) * cycle.TICK)


def _nominal(stage, leg, path, nominal_start):
    if "nominal_commands" in leg:
        return np.vstack((nominal_start, _poses(leg["nominal_commands"])))
    if stage == "READY":
        axis = np.abs(path[-1] - path[0]).argmax()
        displacement = path[-1, axis] - path[0, axis]
        nominal = path.copy()
        if abs(displacement) > 1e-12:
            fraction = np.clip((path[:, axis] - path[0, axis]) / displacement, 0., 1.)
            nominal[:, cycle.ELBOW] += fraction * cycle.BIAS
        return nominal
    if stage == "PREGRASP":
        nominal = path.copy()
        nominal[:, cycle.ELBOW] += cycle.BIAS
        return nominal
    return None


def _departure(scene, measured, command, samples, count):
    """Permit a short upward departure from inside the existing cube margin."""
    if type(count) is not int or not 0 < count < len(samples):
        raise ValueError("복귀 이탈 구간 형식 오류")
    reference = scene.measure(measured, "PREGRASP")
    center = scene.tool()[0].copy()
    prefix = np.vstack((measured, command, samples[:count]))

    def ordered(path):
        for left, right in zip(path[:-1], path[1:]):
            subdivisions = max(1, math.ceil(np.abs(right-left).max() / MAX_SAMPLE_STEP))
            yield from np.linspace(left, right, subdivisions, endpoint=False)
        yield path[-1]

    def rounded(path):
        return np.rint(np.asarray(path) / cycle.TICK) * cycle.TICK

    floor_min, cube_min = math.inf, math.inf
    for trace in (ordered(prefix), rounded(list(ordered(prefix))), ordered(rounded(prefix))):
        tallest = reference["floor_mm"]
        for q in trace:
            sample = scene.measure(q, "PREGRASP")
            height = sample["floor_mm"]
            # The whole jaw stays above the cube and within the narrow
            # upward corridor. One millimeter accounts for encoder rounding.
            if (sample["effective_floor_mm"] <= 2000 * scene.half
                    or height < tallest - 1. or height > reference["floor_mm"] + 12.
                    or np.linalg.norm(scene.tool()[0][:2] - center[:2]) > MAX_DEPARTURE_XY_M):
                raise ValueError("복귀 이탈 중 집게 높이 또는 수평 이동 한계 초과")
            tallest = max(tallest, height)
            floor_min = min(floor_min, height)
            cube_min = min(cube_min, sample["cube_mm"])
    return floor_min, cube_min


def _departure_rows(measure, measured, command, samples):
    """Find where direct travel reaches the regular READY clearance."""
    try:
        for q in np.vstack(_geometry(np.vstack((measured, command)))):
            measure(q, "READY")
        return 0
    except ValueError as start_error:
        for index, q in enumerate(samples[:int(MAX_DEPARTURE_S / cycle.PERIOD)], start=1):
            try:
                measure(q, "READY")
                measure(np.rint(q / cycle.TICK) * cycle.TICK, "READY")
                return index
            except ValueError:
                continue
        raise ValueError("복귀 초반에 큐브 여유를 확보하지 못했습니다") from start_error


class Departure:
    """Check measured poses until the jaws clear the ordinary READY margin."""

    def __init__(self, engine, start, cube, height):
        self.scene = Scene(engine, cube, height_error_mm=height, board_workspace=True)
        self.floor = self.scene.measure(start, "PREGRASP")["effective_floor_mm"]
        self.xy = self.scene.tool()[0][:2].copy()

    def cleared(self, q):
        sample = self.scene.measure(q, "PREGRASP")
        height = sample["effective_floor_mm"]
        if height <= 2000*self.scene.half or height < self.floor - 1.:
            raise ValueError(f"복귀 초반 집게 높이 이탈 (출발 {self.floor:.3f} mm, "
                             f"현재 {height:.3f} mm, 변화 {height-self.floor:+.3f} mm)")
        try:
            self.scene.measure(q, "READY")
            return True
        except ValueError:
            if np.linalg.norm(self.scene.tool()[0][:2] - self.xy) > MAX_DEPARTURE_XY_M:
                raise ValueError("복귀 초반 수평 이탈 한계 초과")
            return False


def _lead_grid(scene, start, samples, lead, departure, measure):
    """Check every admissible shoulder/elbow offset, including the taper."""
    base = scene.measure(start, "PREGRASP")["effective_floor_mm"]
    center = scene.tool()[0][:2].copy()
    floor_min, cube_min = math.inf, math.inf
    for k, row in enumerate(samples[:lead+motion.LEAD_TICKS], 1):
        cap = min(motion.LEAD_TICKS, lead+motion.LEAD_TICKS-k)
        variants = np.array([motion.lead_command(row, (i, j))
                             for i in range(cap+1) for j in range(cap+1)])
        near = k < departure
        for q in np.vstack((variants, np.rint(variants/cycle.TICK)*cycle.TICK)):
            if near:
                sample = scene.measure(q, "PREGRASP")
                height = sample["effective_floor_mm"]
                if (height <= 2000*scene.half or not base-1. <= height <= base+12.
                        or np.linalg.norm(scene.tool()[0][:2]-center) > MAX_DEPARTURE_XY_M):
                    raise ValueError("복귀 출발 보정 범위가 이탈 공간을 벗어납니다")
            else:
                sample = measure(q, "READY")
            floor_min = min(floor_min, sample["floor_mm"])
            cube_min = min(cube_min, sample["cube_mm"])
    return floor_min, cube_min


def _trim_paths(stage, goal, following):
    """Every allowed encoder trim and its handoff back onto the nominal path."""
    for direction in motion.trim_directions(stage):
        ramp = [motion.shifted(goal, direction, i) for i in range(motion.TRIM_TICKS+1)]
        yield np.asarray(ramp)
        if following is not None:
            head = following["commands"][:motion.TRIM_TICKS//2]
            for ticks in range(1, len(ramp)):
                blend = motion.blend_back(goal, head, direction, ticks)
                yield np.asarray([ramp[ticks], *blend])


def _approach_samples(goal, traces, slow_from, separate_nominal):
    """Keep every interpolated and encoder-rounded pose. Exact wins on overlaps."""
    # traces[0] includes the prior hold at row zero. A zero-based slow_from
    # therefore also includes the edge leading into the first slow command.
    path, *others = traces
    if not isinstance(slow_from, (int, np.integer)) or not 0 <= slow_from < len(path)-1:
        raise ValueError("정밀 검사 시작 지점이 경로 밖입니다")
    nominal = others.pop()
    # NEXT provides the original 41 samples instead of the retimed commands.
    # The earlier of the two points bracketing 78% starts its final descent.
    split = int(.78 * (len(nominal)-2)) + 1 if separate_nominal else slow_from
    # Put the stationary command first. The first occurrence from unique
    # identifies its full precision report even if also present in a dwell.
    exact = [path[-1:], goal[None, :], *_geometry(path[slow_from:]), *_geometry(nominal[split:])]
    for option in cycle.hover_options(goal, path[-1])[1:]:
        exact.extend(_geometry(np.vstack((path[-1], option))))
    rest = [*_geometry(path[:slow_from+1]), *_geometry(nominal[:split+1])]
    for trace in others:
        rest.extend(_geometry(trace))
    boundary = sum(map(len, exact))
    samples, indices = np.unique(np.vstack((*exact, *rest)), axis=0, return_index=True)
    return samples, indices < boundary, int(indices.argmin())


def screen(engine, start, legs, cube, *, height_error_mm, start_command=None,
           slow_from=None, ready_cache=None):
    """Check the measured-to-hold transition and new commands around one observed cube."""
    sequence = tuple(leg["name"] for leg in legs)
    if sequence not in SEQUENCES:
        raise ValueError("열린 집게 시험의 이동 구간이 올바르지 않습니다")
    measured = _poses([start])[0]
    command = measured if start_command is None else _poses([start_command])[0]
    rows = [_poses(leg["commands"]) for leg in legs]
    goals = _poses([leg["goal"] for leg in legs])
    issued = np.vstack(rows if start_command is None else [command, *rows])
    issue = first_issue(np.arange(1, len(issued) + 1) * cycle.PERIOD, issued, measured,
                        engine.low, engine.high, engine.steps, 30, engine.speeds)
    if issue:
        raise ValueError(f"드라이버 추종 사전 검사 {issue}")

    approach = sequence[-1] == "PREGRASP"
    retreat = sequence == motion.RETURN_STAGES
    if approach or retreat:
        from random_clearance import ApproachScene
        scene = ApproachScene(engine, cube, height_error_mm=height_error_mm, board_workspace=True)
    else:
        scene = Scene(engine, cube, height_error_mm=height_error_mm, board_workspace=True)
    floor_min = cube_min = math.inf
    cache = {}
    reused = 0
    retreat_cached = 0
    terminal = None

    def measure(q, stage, *, precise=False):
        nonlocal retreat_cached
        # READY and BACK_READY both apply the same stand-off geometry.
        key = (stage, precise, q.tobytes())
        if key not in cache:
            cache[key] = scene.exact(q, stage) if precise else scene.measure(q, stage)
        elif retreat:
            retreat_cached += 1
        return cache[key]

    previous, nominal_start = command, measured
    departure = 0
    if sequence in (motion.READY_ONLY, motion.HOME_ONLY):
        departure = _departure_rows(measure, measured, command, rows[0])
    for index, (stage, leg, samples, goal) in enumerate(zip(sequence, legs, rows, goals, strict=True)):
        if stage == "READY" and ready_cache is not None:
            # The prefix is reused only between wrist candidates in this
            # request. Never carry geometric decisions to another observation.
            key = (tuple(cube), height_error_mm, measured.tobytes(), command.tobytes(),
                   samples.tobytes(), goal.tobytes())
            if key in ready_cache:
                floor_min, cube_min, reused = ready_cache[key]
                previous, nominal_start = samples[-1], goal
                continue
        if departure:
            floor_min, cube_min = _departure(scene, measured, command, samples, departure)
            lead = leg.get("lead_rows", 0)
            if not departure <= lead <= int(MAX_DEPARTURE_S / cycle.PERIOD):
                raise ValueError("복귀 전에 필요한 초기 상승 구간이 없습니다")
            floor, gap = _lead_grid(scene, measured, samples, lead, departure, measure)
            floor_min, cube_min = min(floor_min, floor), min(cube_min, gap)
            path = samples[departure-1:]
            traces = [path]
        else:
            path = np.vstack((previous, samples))
            traces = [path]
            if index == 0:
                traces.append(np.vstack((measured, command)))
        nominal = _nominal(stage, leg, path, nominal_start)
        if nominal is not None:
            traces.append(nominal)
        if stage == "PREGRASP":
            checks, precise, last_index = _approach_samples(goal, traces, slow_from, "nominal_commands" in leg)
        else:
            checks = np.unique(np.vstack(([goal], *(sample for trace in traces for sample in _geometry(trace)))),
                               axis=0)
        # Within the original pickup zone, withdrawing an open gripper uses
        # PREGRASP's zero-contact terminal geometry. READY checks remain strict.
        geom_stage = "PREGRASP" if stage in ("PREGRASP", "RETREAT") else "READY"
        if retreat:
            stops = {q.tobytes() for q in (goal, path[0], path[-1])}
        for i, q in enumerate(checks):
            if retreat:
                sample = measure(q, geom_stage, precise=q.tobytes() in stops)
            elif not approach:
                sample = measure(q, geom_stage)
            elif stage == "PREGRASP" and precise[i]:
                sample = scene.exact(q, stage)
                if i == last_index:
                    terminal = sample
            else:
                sample = scene.measure(q, stage)
            floor_min = min(floor_min, sample["floor_mm"])
            cube_min = min(cube_min, sample["cube_mm"])
        if stage == "READY" and ready_cache is not None:
            ready_cache[key] = floor_min, cube_min, len(checks)
        if stage == "RETREAT":
            for q in (goal, path[-1], np.rint(path[-1] / cycle.TICK) * cycle.TICK):
                measure(q, "READY", precise=retreat)
        if stage in motion.RETURN_NAMES:
            following = legs[index+1] if stage == "RETREAT" else None
            paths = _trim_paths(stage, goal, following)
            trims = np.unique(np.vstack([trace for p in paths for trace in _geometry(p)]), axis=0)
            for q in trims:
                sample = measure(q, "READY")
                floor_min = min(floor_min, sample["floor_mm"])
                cube_min = min(cube_min, sample["cube_mm"])
        previous = samples[-1]
        nominal_start = goal
    extra = {}
    if approach:
        if terminal is None:
            raise ValueError("파지 직전 최종 명령 정밀 검사 결과 누락")
        extra["approach_checks"] = dict(fast=scene.fast_count, exact=scene.exact_count, cached=reused)
    else:
        terminal = measure(previous, "READY", precise=retreat)
        if retreat:
            extra["retreat_checks"] = dict(fast=scene.fast_count, exact=scene.exact_count, cached=retreat_cached)
    return dict(floor_mm=floor_min, cube_mm=cube_min, effective_floor_mm=floor_min - height_error_mm,
                height_error_mm=height_error_mm, terminal=terminal, **extra,
                held_model=False, empty=False, departure_rows=departure,
                lead_ticks=motion.LEAD_TICKS if departure else 0,
                return_trim_ticks=motion.TRIM_TICKS if sequence[-1] in motion.RETURN_NAMES else 0)
