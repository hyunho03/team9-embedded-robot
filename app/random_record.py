"""Validate a completed random PREGRASP hold before planning a fresh retreat."""

import json
import math
from itertools import groupby
from pathlib import Path

from direct_run import validate_cube_unchanged
from elbow_correction import SETTLE_TOLERANCE, TICK
from fix6_motion import HOLD_AT
from pick_motion import HOLD_DRIFT
from random_path import targets
from random_vision import CAMERA_XY_OFFSET_MM
from robot_io import _numbers


_MOTION_EVENTS = {"armed", "manual_rearmed", "prepare_command", "sent", "stopped",
                  "pick_interrupted", "cycle_interrupted", "retreat_interrupted", "random_motion_interrupted"}
_HOLD_SAVES = {"stopped", "pregrasp_saved", "pregrasp"}
_MOTION_STATES = {"approaching", "retreating"} | _HOLD_SAVES
_CLAIM = "retreat_started.json"
_READY_CLAIM = "ready_recovery_started.json"
_JOURNAL_PATTERNS = (
    "random_pregrasp_*/events.jsonl", "random_loop_*/events.jsonl", "pick_*/events.jsonl",
    "pose_cycle_*.jsonl", "cube_release_*.jsonl", "ruler_*.jsonl",
    "fix[567]_*/session.jsonl",
)
_ACTUATION_EVENTS = {"armed", "manual_rearmed", "prepare_command", "sent",
                     "hold_reapplied", "stopped", "direct_settled_hold_ack"}


def _rows(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def _motion(row):
    return (row.get("event") in _MOTION_EVENTS or row.get("motor_output") is True
            or (row.get("event") == "session" and row.get("status") in _MOTION_STATES))


def find_source(logs, folder=None):
    """Select the last PREGRASP journal, skipping subsequent read-only runs."""
    logs = Path(logs).resolve()
    if folder is not None:
        folder = Path(folder).resolve()
        if folder.parent != logs or not folder.name.startswith("random_pregrasp_"):
            raise ValueError("이 설치의 logs/random_pregrasp_... 폴더를 지정하세요")
    candidates = sorted(logs.glob("random_pregrasp_*/events.jsonl"),
                        key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for journal in candidates:
        if any(_motion(row) for row in _rows(journal)):
            if folder is not None and journal.parent != folder:
                raise ValueError("지정한 회차 이후 다른 구동 회차가 있습니다")
            return journal.parent
    raise ValueError("정착 기록이 있는 PREGRASP 회차를 찾지 못했습니다")


def choose_return(logs):
    """Select the latest recorded actuation; the caller validates its full history."""
    logs = Path(logs).resolve()
    journals = sorted(((path.stat().st_mtime_ns, path)
                       for pattern in _JOURNAL_PATTERNS for path in logs.glob(pattern)), reverse=True)
    for _, group in groupby(journals, key=lambda item: item[0]):
        # Filesystems may report the same write time for multiple journals.
        movements = []
        for _, path in group:
            final = None
            for row in _rows(path):
                if (row.get("event") in _ACTUATION_EVENTS or row.get("motor_output") is True
                        or (str(row.get("event", "")).endswith("_interrupted")
                            and row.get("last_sent_rad") is not None)):
                    final = row
            if final is not None:
                stamp = final.get("monotonic_s")
                if type(stamp) not in (int, float) or not math.isfinite(stamp):
                    raise ValueError(f"구동 기록 시각이 올바르지 않습니다 ({path.relative_to(logs)})")
                movements.append((stamp, path, final))
        if not movements:
            continue

        movements.sort(reverse=True, key=lambda item: item[0])
        if len(movements) > 1 and movements[0][0] == movements[1][0]:
            raise ValueError("같은 시각의 구동 기록이 여러 개 있습니다")
        _, journal, final = movements[0]
        folder = journal.parent
        if folder.name.startswith("random_pregrasp_"):
            if (folder / _CLAIM).exists():
                raise ValueError("최근 PREGRASP 자세는 이미 복귀에 사용했습니다")
            if final.get("event") == "stopped" and final.get("stage") == "PREGRASP":
                return "pregrasp", folder
        elif folder.name.startswith("random_loop_"):
            if (folder / _READY_CLAIM).exists():
                raise ValueError("최근 중단 자세는 이미 복귀에 사용했습니다")
            if final.get("event") == "random_motion_interrupted":
                if (final.get("stage") == "RETREAT"
                        and str(final.get("reason", "")).startswith("RETREAT 정착 실패 ")):
                    return "interrupted", folder
                if (final.get("stage") == "BACK_READY"
                        and final.get("reason") == "READY 복귀 초반 집게 높이 이탈"
                        and final.get("progress") == 1.):
                    return "interrupted", folder
        raise ValueError(f"최근 구동 기록에서 자동 복귀 출발 자세를 확인할 수 없습니다 ({journal.relative_to(logs)})")
    raise ValueError("복귀 출발 자세에 사용할 구동 기록이 없습니다")


def _require_latest(journal, stopped_at, logs, *, baseline_journal=None, linked_journal=None):
    # Reports and camera-only runs can postdate the source without moving the
    # arm. Any recorded actuation after the source hold invalidates the anchor.
    baseline = (baseline_journal or journal).stat().st_mtime_ns
    for pattern in _JOURNAL_PATTERNS:
        for path in logs.glob(pattern):
            # _load_hold already checks everything after the source stop,
            # including its session saves. The RETREAT journal is checked separately.
            if path in (journal, baseline_journal, linked_journal) or path.stat().st_mtime_ns < baseline:
                continue
            for line, row in enumerate(_rows(path), 1):
                if _motion(row) and row.get("monotonic_s", math.inf) > stopped_at:
                    raise ValueError(f"정지 기록 이후 다른 구동 기록이 있습니다 "
                                     f"({path.relative_to(logs)} {line}행, {row.get('event')} "
                                     f"{row.get('status') or row.get('stage') or ''})")


def load(folder, *, logs, identity, settings, gid, height_from=None):
    logs = Path(logs).resolve()
    folder = find_source(logs, folder)
    journal = folder / "events.jsonl"
    if (folder / _CLAIM).exists():
        raise ValueError("이미 후퇴를 시도한 PREGRASP 회차입니다")
    source = _load_hold(folder, identity, settings, gid, height_from)
    _require_latest(journal, source["stopped_at"], logs)
    return source


def _load_hold(folder, identity, settings, gid, height_from):
    journal = folder / "events.jsonl"
    data = json.loads((folder / "session.json").read_bytes())
    if (data.get("schema") != "random_pregrasp_v2" or data.get("status") not in
            ("pregrasp", "pregrasp_saved", "stopped") or data.get("driver_gid") != gid.hex()):
        raise ValueError("PREGRASP 완료 상태 또는 현재 드라이버가 기존 기록과 다릅니다")
    if (data.get("identity") != identity or data.get("settings") != settings
            or data.get("camera_xy_offset_mm") != list(CAMERA_XY_OFFSET_MM)):
        raise ValueError("PREGRASP 기록과 장비·보정 설정이 다릅니다")
    if not data.get("height_from") or (height_from is not None
            and Path(data["height_from"]).resolve() != Path(height_from).resolve()):
        raise ValueError("PREGRASP 당시 빈 판 측정 회차와 다릅니다")

    stopped = list(_numbers(data["stopped_rad"], 6, "Stopped PREGRASP"))
    command = list(_numbers(data["last_command_rad"], 6, "Held PREGRASP command"))
    board_pose = list(_numbers(data["board_pose_m_rad"], 3, "Board cube pose"))
    rechecked = list(_numbers(data["recheck_m_rad"], 3, "Rechecked board cube pose"))
    for pose in (board_pose, rechecked):
        targets(pose, settings["offset_mm"])
    validate_cube_unchanged(board_pose, rechecked)
    rows = list(_rows(journal))
    arms = [i for i, row in enumerate(rows) if row["event"] == "armed"]
    stops = [i for i, row in enumerate(rows) if row["event"] == "stopped"]
    if (len(arms) != 1 or len(stops) != 1 or arms[0] >= stops[0]
            or rows[stops[0]].get("stage") != "PREGRASP"
            or any(row["event"] in {"pick_interrupted", "retreat_interrupted", "cycle_interrupted",
                                     "random_motion_interrupted"}
                   for row in rows)):
        raise ValueError("한 번의 성공한 PREGRASP 구동과 정착 기록이 필요합니다")
    travel = rows[arms[0] + 1:stops[0]]
    stages = [row.get("name") for row in travel if row["event"] == "stage"]
    sent = [row for row in travel if row["event"] == "sent"]
    arrived = [row for row in travel if row["event"] == "arrived"]
    for row in rows[stops[0] + 1:]:
        if (row["event"] == "session" and row.get("status") in _HOLD_SAVES
                and row.get("motor_output") is not True):
            continue
        if _motion(row):
            raise ValueError(f"PREGRASP 정지 이후 추가 구동 기록이 있습니다 ({folder.name}, {row['event']})")
    if (stages not in (["READY", "PREGRASP"], ["PREGRASP"]) or not sent or not arrived
            or any(row.get("stage") not in stages for row in sent)
            or sent[-1].get("stage") != "PREGRASP" or sent[-1].get("command_rad") != command
            or arrived[-1].get("name") != "PREGRASP" or arrived[-1].get("command_rad") != command):
        raise ValueError("PREGRASP 종료 지령 또는 이후 구동 기록이 일치하지 않습니다")

    stop = rows[stops[0]]
    ack = stop["hold"]
    feedback = stop["feedback_stamp_ns"]
    stamp = ack["stamp_ns"]
    stop_time = stop["monotonic_s"]
    held = list(_numbers(ack["command"], 6, "Acknowledged PREGRASP command"))
    if (stop.get("joints_rad") != stopped or any(abs(a-b) > 1e-9 for a, b in zip(held, command))
            or type(feedback) is not int or type(stamp) is not int or not 0 < stamp <= feedback
            or type(stop_time) not in (float, int) or not math.isfinite(stop_time)
            or not .55-1e-9 <= command[-1] <= .55+TICK+1e-9
            or abs(stopped[-1] - command[-1]) > SETTLE_TOLERANCE):
        raise ValueError("열린 집게 PREGRASP 유지 응답이 기록과 다릅니다")
    snapshots = [row for row in rows[:arms[0]] if row["event"] == "camera_snapshot"]
    if ([row.get("stage") for row in snapshots] != ["before", "recheck"]
            or snapshots[0].get("board_pose") != board_pose
            or snapshots[-1].get("board_pose") != rechecked):
        raise ValueError("PREGRASP 구동 당시 카메라 좌표 기록이 일치하지 않습니다")
    return dict(folder=folder, board_pose=board_pose, rechecked=rechecked, stopped=stopped,
                command=command, feedback_stamp_ns=feedback, stopped_at=stop_time)


def _interruption(folder, logs, *, claimed_by=None):
    folder = Path(folder).resolve()
    if folder.parent != logs or not folder.name.startswith("random_loop_"):
        raise ValueError("이 설치의 logs/random_loop_... 폴더를 지정하세요")
    claim_path = folder / _READY_CLAIM
    if claimed_by is not None:
        accepted = json.loads(claim_path.read_bytes())
        if Path(accepted["recovery_log"]).resolve() != claimed_by:
            raise ValueError("READY 복귀 승인 기록과 세션 경로가 다릅니다")
    elif claim_path.exists():
        raise ValueError("이미 READY 복귀를 시도한 후퇴 회차입니다")
    journal = folder / "events.jsonl"
    rows = list(_rows(journal))
    plans = [i for i, row in enumerate(rows)
             if row.get("event") in ("retreat_plan", "ready_recovery_plan")]
    if not plans:
        raise ValueError("저장된 수직 후퇴 경로가 없습니다")
    plan = rows[plans[-1]]
    source = Path(plan["source"]).resolve()
    heading = "random_loop_" if plan["event"] == "ready_recovery_plan" else "random_pregrasp_"
    if source.parent != logs or source == folder or not source.name.startswith(heading):
        raise ValueError("복귀 계획의 원본 경로가 올바르지 않습니다")
    return source, plan, journal, rows[:plans[-1]], rows[plans[-1] + 1:]


def interrupted_pregrasp(folder, *, logs):
    """Locate the PREGRASP whose saved calibration the recovery must use."""
    logs = Path(logs).resolve()
    source, plan, journal, _, _ = _interruption(folder, logs)
    if plan["event"] == "ready_recovery_plan":
        source, prior_plan, _, _, _ = _interruption(source, logs, claimed_by=journal)
        if prior_plan["event"] != "retreat_plan":
            raise ValueError("최초 READY 복귀의 출발 이탈 실패만 다시 복구할 수 있습니다")
    return source


def load_interrupted(folder, *, logs, identity, settings, driver_gid, height_from=None):
    """Validate the original retreat and, if present, its failed READY departure."""
    logs = Path(logs).resolve()
    evidence = _interruption(folder, logs)
    source, plan, journal, _, _ = evidence
    if plan["event"] == "ready_recovery_plan":
        prior = _interruption(source, logs, claimed_by=journal)
        if prior[1]["event"] != "retreat_plan":
            raise ValueError("최초 READY 복귀의 출발 이탈 실패만 다시 복구할 수 있습니다")
        retreat, hold = _check_retreat(prior, identity, settings, driver_gid, height_from)
        ready = _check_departure(evidence, retreat)
        _require_latest(journal, hold["stopped_at"], logs,
                        baseline_journal=prior[0] / "events.jsonl", linked_journal=prior[2])
        return ready
    retreat, hold = _check_retreat(evidence, identity, settings, driver_gid, height_from)
    _require_latest(journal, hold["stopped_at"], logs, baseline_journal=source / "events.jsonl")
    return retreat


def _check_retreat(details, identity, settings, driver_gid, height_from):
    source, plan, journal, earlier, segment = details
    accepted = json.loads((source / _CLAIM).read_bytes())
    if Path(accepted["retreat_log"]).resolve() != journal:
        raise ValueError("PREGRASP 후퇴 승인 기록과 세션 경로가 다릅니다")
    hold = _load_hold(source, identity, settings, driver_gid, height_from)
    if (plan.get("pose") != hold["board_pose"] or plan.get("origin") != hold["command"]
            or any(_motion(row) and row.get("monotonic_s", math.inf) > hold["stopped_at"]
                   for row in earlier)):
        raise ValueError("후퇴 계획과 PREGRASP 정지 기록이 일치하지 않습니다")

    evidence = ("retreat_approved", "armed", "stage", "sent", "arrived",
                "stopped", "random_motion_interrupted", "aborted")
    rows = [row for row in segment if _motion(row) or row.get("event") in evidence]
    events = [row["event"] for row in rows]
    if (events[:3] != ["retreat_approved", "armed", "stage"]
            or len(rows) < 6 or any(event != "sent" for event in events[3:-2])
            or events[-2:] != ["random_motion_interrupted", "aborted"]
            or rows[0].get("source") != plan["source"]):
        raise ValueError("RETREAT 정착 실패까지의 단일 구동 기록이 필요합니다")
    stage, sent, failure = rows[2], rows[-3], rows[-2]
    goal = list(_numbers(stage["goal_rad"], 6, "RETREAT goal"))
    stopped = list(_numbers(failure["joints_rad"], 6, "Interrupted RETREAT feedback"))
    command = list(_numbers(failure["last_sent_rad"], 6, "Interrupted RETREAT command"))
    feedback = failure["feedback_stamp_ns"]
    steps = stage["total_steps"]
    since = failure["monotonic_s"]
    if (stage.get("name") != "RETREAT" or any(row.get("stage") != "RETREAT" for row in rows[3:-1])
            or failure.get("phase") != "sent" or failure.get("stop_error") is not None
            or not failure.get("reason", "").startswith("RETREAT 정착 실패 ")
            or rows[-1].get("reason") != failure["reason"]
            or type(steps) is not int or steps <= 0 or failure.get("total_steps") != steps
            or failure.get("progress") != steps or failure.get("dwell_left") != 1
            or not hold["stopped_at"] < plan["monotonic_s"] < stage["monotonic_s"]
                   <= sent["monotonic_s"] <= since < rows[-1]["monotonic_s"]
            or type(feedback) is not int or not hold["feedback_stamp_ns"] < feedback
            or sent.get("feedback_stamp_ns") != feedback
            or sent.get("joints_rad") != stopped or sent.get("command_rad") != command
            or failure.get("command_rad") != command or failure.get("goal_rad") != goal):
        raise ValueError("RETREAT의 최종 명령과 정착 실패 기록이 일치하지 않습니다")
    if (not .55 - HOLD_DRIFT <= stopped[-1] <= .55 + TICK
            or not .55 - HOLD_DRIFT <= command[-1] <= .55 + TICK
            or any(abs(a-b) >= (HOLD_AT if i in (1, 2, 3) else HOLD_DRIFT)
                   for i, (a, b) in enumerate(zip(stopped, command)))):
        raise ValueError("RETREAT 실패 자세가 열린 집게 또는 추종 범위를 벗어났습니다")
    return dict(folder=journal.parent, board_pose=hold["board_pose"], stopped=stopped,
                command=command, feedback_stamp_ns=feedback, aborted_at=rows[-1]["monotonic_s"]), hold


def _check_departure(details, retreat):
    source, plan, journal, earlier, segment = details
    actions = {"ready_recovery_approved", "armed", "hold_reapplied", "stage", "sent",
               "random_motion_interrupted", "aborted", "arrived", "departure_clear"}
    rows = [row for row in segment if row.get("event") in actions or _motion(row)]
    if ([row["event"] for row in rows] != ["ready_recovery_approved", "armed", "hold_reapplied",
                                          "stage", "sent", "random_motion_interrupted", "aborted"]
            or any(_motion(row) or row.get("event") in actions for row in earlier)):
        raise ValueError("READY 복귀에서 첫 명령 후 이탈 감시로 중단된 기록이 필요합니다")
    approved, armed, held, stage, sent, failure, aborted = rows
    start = list(_numbers(plan["start"], 6, "READY plan start"))
    initial = list(_numbers(armed["joints_rad"], 6, "READY armed feedback"))
    origin = list(_numbers(held["command_rad"], 6, "READY start command"))
    measured = list(_numbers(sent["joints_rad"], 6, "First BACK_READY feedback"))
    command = list(_numbers(sent["command_rad"], 6, "First BACK_READY command"))
    stopped = list(_numbers(failure["joints_rad"], 6, "Interrupted BACK_READY feedback"))
    following = list(_numbers(failure["command_rad"], 6, "Rejected BACK_READY command"))
    goal = list(_numbers(stage["goal_rad"], 6, "BACK_READY goal"))
    times = [row["monotonic_s"] for row in (plan, *rows)]
    feedback = failure.get("feedback_stamp_ns")
    sent_stamp = sent.get("feedback_stamp_ns")
    steps = stage.get("total_steps")
    departure = plan.get("screen", {}).get("departure_rows")
    if (Path(approved["source"]).resolve() != source
            or plan.get("pose") != retreat["board_pose"] or plan.get("rise_mm") != 0.
            or plan.get("origin") != origin or held.get("joints_rad") != initial
            or not all(type(t) in (int, float) and math.isfinite(t) for t in times)
            or retreat["aborted_at"] >= times[0]
            or any(left >= right for left, right in zip(times, times[1:]))
            or stage.get("name") != "BACK_READY" or sent.get("stage") != "BACK_READY"
            or failure.get("stage") != "BACK_READY" or failure.get("phase") != "move"
            or failure.get("stop_error") is not None
            or failure.get("reason") != "READY 복귀 초반 집게 높이 이탈"
            or aborted.get("reason") != failure["reason"]
            or type(steps) is not int or type(departure) is not int or not 1 < departure < steps
            or failure.get("total_steps") != steps or failure.get("progress") != 1.
            or type(sent_stamp) is not int or type(feedback) is not int
            or not retreat["feedback_stamp_ns"] < sent_stamp < feedback
            or failure.get("last_sent_rad") != command or failure.get("goal_rad") != goal
            or origin != start[:5] + [max(.55, start[-1])]
            or any(q[-1] != origin[-1] for q in (goal, command, following))
            or not .55 <= origin[-1] <= .55 + TICK):
        raise ValueError("READY 복귀 첫 명령과 이탈 중단 기록이 일치하지 않습니다")
    if (any(abs(a-b) > (.015 if i in (1, 2) else .005)
            for i, (a, b) in enumerate(zip(start, retreat["stopped"])))
            or any(abs(a-b) > .005 for a, b in zip(initial, start))
            or any(not .55-HOLD_DRIFT <= q[-1] <= .55+TICK for q in (measured, stopped))
            or any(abs(a-b) >= (HOLD_AT if i in (1, 2, 3) else HOLD_DRIFT)
                   for i, (a, b) in enumerate(zip(stopped, command)))
            or any(abs(a-b) > limit*.2*.05+1e-9
                   for previous, target in ((origin, command), (command, following))
                   for a, b, limit in zip(previous, target, (.35, .35, .35, .45, .55, .60)))):
        raise ValueError("READY 출발 및 중단 자세의 열림·추종 범위를 벗어났습니다")
    return dict(folder=journal.parent, board_pose=retreat["board_pose"], stopped=stopped,
                command=command, feedback_stamp_ns=feedback, departure_retry=True,
                recovery_start=initial, recovery_origin=origin)


def claim(source, destination):
    """Mark the hold consumed immediately before attempting a retreat."""
    path = source["folder"] / _CLAIM
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump({"retreat_log": str(destination)}, stream)
            stream.write("\n")
    except FileExistsError as exc:
        raise ValueError("이미 후퇴를 시도한 PREGRASP 회차입니다") from exc


def claim_ready(source, destination):
    """Consume an interrupted retreat before arming its READY recovery."""
    try:
        with (source["folder"] / _READY_CLAIM).open("x", encoding="utf-8") as stream:
            json.dump({"recovery_log": str(destination)}, stream)
            stream.write("\n")
    except FileExistsError as exc:
        raise ValueError("이미 READY 복귀를 시도한 후퇴 회차입니다") from exc
