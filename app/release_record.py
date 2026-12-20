"""Validate a completed RELEASE that stopped before it could retreat."""
import json
import math
from pathlib import Path

import pick_motion as motion
import pose_cycle as cycle
import release_motion
from robot_io import JOINTS, _numbers


def _event(events, kind):
    matches = [(index, row) for index, row in enumerate(events) if row["event"] == kind]
    if len(matches) != 1:
        raise ValueError(f"복구 로그에서 {kind} 기록을 한 건으로 확인할 수 없습니다")
    return matches[0]


def load_resume(source_session_path, resume_log, rig, gid, survey_mm):
    """Return the verified stop encoders, their timestamp and the frozen obstacle."""
    src = source_session_path.resolve()
    resume_log = resume_log.resolve()
    if resume_log.parent != src.parent.parent or not resume_log.match("cube_release_*.jsonl"):
        raise ValueError("같은 설치의 logs/cube_release_*.jsonl 파일이 필요합니다")
    claim = json.loads(src.with_name("release_started.json").read_bytes())
    if Path(claim["log"]).resolve() != resume_log:
        raise ValueError("파지 회차의 열기 시작 기록과 지정한 복구 로그가 다릅니다")
    events = [json.loads(line) for line in resume_log.read_bytes().splitlines()]
    return validate_resume(events, src.parent, rig, gid, survey_mm)


def validate_resume(events, source_folder, rig, gid, survey_mm):
    config_i, config = _event(events, "initial_configuration")
    profile_i, profile = _event(events, "driver_profile")
    recovery_i, recovery = _event(events, "recovery_start")
    confirm_i, confirm = _event(events, "support_confirmed")
    plan_i, plan_row = _event(events, "plan")
    armed_i, armed = _event(events, "armed")
    stage_i, stage = _event(events, "stage")
    arrived_i, arrived = _event(events, "arrived")
    stopped_i, stopped = _event(events, "stopped")
    abort_i, abort = _event(events, "aborted")
    checkpoints = (config_i, profile_i, recovery_i, confirm_i, plan_i, armed_i,
                   stage_i, arrived_i, stopped_i, abort_i)
    if checkpoints != tuple(sorted(checkpoints)) or abort_i != len(events)-1:
        raise ValueError("열기 완료와 후퇴 전 중단 기록의 순서가 다릅니다")
    if (config["identity"] != rig or profile["profile"]["sha256"] != rig["hashes"]["driver.joints.yaml"]
            or profile["profile"].get("fix4_settled_hold") is not True
            or recovery["source"] != str(source_folder) or recovery["driver_gid"] != gid.hex()):
        raise ValueError("열기 기록의 장비·드라이버·파지 회차 불일치")
    if (plan_row["operation"] != "release" or stage["name"] != "RELEASE"
            or arrived["name"] != "RELEASE" or stopped["stage"] != "RELEASE"
            or any(row["event"] != "open_stop_rejected" for row in events[stopped_i+1:abort_i])):
        raise ValueError("열기 이후 후퇴를 시작했거나 정지 이력을 확인할 수 없습니다")

    opening = plan_row["plan"]
    start = list(_numbers(confirm["joints_rad"], 6, "release start"))
    if len(opening["legs"]) != 1 or opening["legs"][0]["name"] != "RELEASE":
        raise ValueError("단일 집게 열기 계획이 필요합니다")
    goal = [*start[:5], .55]
    leg = opening["legs"][0]
    if (opening["start"] != start or opening["origin"] != start or leg["goal"] != goal
            or stage["goal_rad"] != goal or arrived["command_rad"] != goal
            or len(leg["commands"]) != stage["total_steps"] + motion.DWELL["RELEASE"]
            or stopped["hold"]["command"] != goal):
        raise ValueError("열기 계획과 드라이버 유지 명령 불일치")
    cycle.direct.validate_start_unchanged(start, _numbers(armed["joints_rad"], 6, "release armed"))
    sent = [row for row in events[stage_i+1:arrived_i] if row["event"] == "sent"]
    all_sent = [row for row in events if row["event"] == "sent"]
    if (not sent or sent != all_sent or sent[-1]["command_rad"] != goal
            or any(row["stage"] != "RELEASE" for row in sent)
            or any(row["event"] in ("pick_interrupted", "cycle_interrupted", "retreat_interrupted")
                   for row in events)):
        raise ValueError("열기만 완료된 명령 기록이 필요합니다")
    previous = start[-1]
    for row in sent:
        command = _numbers(row["command_rad"], 6, "release command")
        feedback = _numbers(row["joints_rad"], 6, "release feedback")
        if (list(command[:5]) != start[:5] or not previous-1e-9 <= command[-1] <= .55
                or command[-1]-previous > motion.JAW_STEP+1e-9):
            raise ValueError("열기 중 팔 이동 또는 집게 명령 범위 초과")
        cycle.near(feedback[:5], start[:5], motion.HOLD_DRIFT, "열기 중 팔 위치", names=JOINTS[:5])
        previous = command[-1]

    opened = list(_numbers(stopped["joints_rad"], 6, "release stopped"))
    for sample in (opened, _numbers(arrived["joints_rad"], 6, "release arrived")):
        cycle.near(sample[:5], start[:5], motion.HOLD_DRIFT, "열기 중 팔 위치", names=JOINTS[:5])
        if not .55-motion.HOLD_DRIFT <= sample[-1] <= .55+cycle.TICK:
            raise ValueError("정지 기록에서 집게 열림을 확인할 수 없습니다")
    stamp = stopped["feedback_stamp_ns"]
    hold_stamp = stopped["hold"]["stamp_ns"]
    if type(stamp) is not int or type(hold_stamp) is not int or not stamp >= hold_stamp > 0:
        raise ValueError("열기 피드백 시각 불일치")
    try:
        release_motion.require_open(opened, start, goal)
    except ValueError as exc:
        if (abort["error_type"] != "ValueError" or abort["reason"] != str(exc)
                or not str(exc).startswith("열기 중 팔 변위:")):
            raise ValueError("열림 이후 팔 변위로 차단된 회차만 후퇴를 재개할 수 있습니다") from exc
    else:
        raise ValueError("열림 이후 팔 변위로 차단된 기록이 필요합니다")

    center = list(_numbers(opening["stationary_cube_center"], 3, "stationary cube center"))
    quat = list(_numbers(opening["stationary_cube_quat"], 4, "stationary cube orientation"))
    supported, survey = _numbers([opening["height_error_mm"], survey_mm], 2, "board height correction mm")
    if (abs(math.hypot(*quat)-1.) > 1e-6 or not 0. <= supported <= 25.
            or not 0. <= survey <= 25. or abs(supported-survey) > 2.):
        raise ValueError("정지 큐브 모델 또는 작업판 높이 기록 불일치")
    return opened, stamp, dict(stationary_cube_center=center, stationary_cube_quat=quat,
                               height_error_mm=max(supported, survey))
