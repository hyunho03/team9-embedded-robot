"""Read the commissioned calibration and optional saved cube position for HOME."""

import json
import math
from pathlib import Path, PurePosixPath
from statistics import median
from types import SimpleNamespace
from zipfile import ZipFile

import p2_alignment
import random_path
import random_record
from driver_profile import read_yaml, validate_config_pair
from random_pregrasp import height_source
from robot_io import JOINTS, _numbers, ordered_positions
from ruler import CONFIG, MAX_OFFSET_MM, direct
from pick_cycle import LOGS


def _read_home(path, config):
    """Read the stationary field_log_v1 HOME with the ROS interpreter alone."""
    with ZipFile(path) as archive:
        names = archive.namelist()
        roots = [PurePosixPath(n).parent for n in names if PurePosixPath(n).name == "metadata.json"]
        if len(roots) != 1:
            raise ValueError("HOME 기록의 metadata.json이 유일하지 않습니다")

        def member(name):
            key = str(roots[0] / name)
            if names.count(key) != 1:
                raise ValueError(f"HOME 기록 파일 누락 또는 중복 {name}")
            return archive.read(key)

        meta = json.loads(member("metadata.json"))
        binding = config["commissioning"]
        if (meta.get("schema") != "field_log_v1" or not meta.get("session_id")
                or meta.get("static_reference") is not True or tuple(meta["joint_names"]) != JOINTS
                or meta["rig_id"] != binding["rig_id"]
                or meta["driver_config"]["sha256"] != binding["driver_config_sha256"]
                or meta["policy_sha256"] != binding["policy_sha256"]
                or json.loads(member("summary.json")).get("status") != "completed"):
            raise ValueError("현재 장비에서 기록한 정지 HOME 파일이 아닙니다")
        rows = [json.loads(line) for line in member("events.jsonl").splitlines() if line.strip()]

    max_age = round(config["max_feedback_age_s"] * 1e9)
    stamps, samples = [], []
    for row in rows:
        if row["stream"] != "feedback":
            continue
        stamp, received = row["source_stamp_ns"], row["receipt_ros_ns"]
        if (row.get("valid") is not True or row.get("issues") or type(stamp) is not int
                or type(received) is not int or stamp <= 0 or not 0 <= received - stamp <= max_age
                or (stamps and not 0 < stamp - stamps[-1] <= max_age)):
            raise ValueError("HOME 관절 피드백 시각 또는 유효성 오류")
        raw = ordered_positions(SimpleNamespace(name=row["raw_names"], position=row["raw_position_rad"]))
        if raw != _numbers(row["driver_rad"], len(JOINTS), "HOME feedback"):
            raise ValueError("HOME 원본과 기록된 관절값 불일치")
        stamps.append(stamp)
        samples.append(raw)
    if len(samples) < 3 or stamps[-1] - stamps[0] < 500_000_000:
        raise ValueError("HOME 정지 기록 부족")
    result = []
    for name, values in zip(JOINTS, zip(*samples), strict=True):
        if max(values) - min(values) > .02:
            raise ValueError(f"HOME 기록 중 관절 변동 {name}")
        joint = config["joints"][name]
        result.append(joint["sign"] * median(values) + joint["offset_rad"])
    return result


def _check_identity(identity, binding, fingerprints):
    if identity.get("rig") != binding["rig_id"] or any(
            identity["hashes"].get(key) != value for key, value in fingerprints.items()):
        raise ValueError("저장 기록과 현재 장비·보정 설정이 다릅니다")


def _cube_pose(folder, binding, fingerprints, offset):
    logs = LOGS.resolve()
    folder = Path(folder).resolve(strict=True)
    if folder.parent != logs or not folder.name.startswith(("random_pregrasp_", "random_loop_")):
        raise ValueError("이 설치의 랜덤 접근 또는 HOME 로그 폴더를 지정하세요")
    journal = (folder / "events.jsonl").resolve(strict=True)
    if journal.parent != folder:
        raise ValueError("큐브 로그가 지정한 회차 폴더에 없습니다")
    rows = list(random_record._rows(journal))
    arms = [i for i, row in enumerate(rows) if row["event"] == "armed"]
    if len(arms) != 1:
        raise ValueError("큐브 로그에서 단일 구동 회차를 확인할 수 없습니다")
    arm = arms[0]
    stop = None
    if folder.name.startswith("random_pregrasp_"):
        session_path = (folder / "session.json").resolve(strict=True)
        if session_path.parent != folder:
            raise ValueError("큐브 좌표 기록이 지정한 회차 폴더에 없습니다")
        session = json.loads(session_path.read_bytes())
        if session.get("schema") != "random_pregrasp_v2" or session.get("status") not in (
                "stopped", "pregrasp_saved", "pregrasp"):
            raise ValueError("완료된 PREGRASP 회차가 필요합니다")
        _check_identity(session["identity"], binding, fingerprints)
        pose = session["board_pose_m_rad"]
        views = [row["board_pose"] for row in rows[:arm]
                 if row["event"] == "camera_snapshot" and row.get("stage") == "before"]
        if views != [pose]:
            raise ValueError("PREGRASP 큐브 좌표와 촬영 기록이 다릅니다")
        stops = [row for row in rows[arm + 1:] if row["event"] == "stopped"
                 and row.get("stage") == "PREGRASP"]
        if len(stops) == 1:
            stop = stops[0]
    else:
        plans = [row for row in rows[:arm] if row["event"] == "home_return_plan"]
        identities = [row["identity"] for row in rows[:arm] if row["event"] == "initial_configuration"]
        if len(plans) != 1 or len(identities) != 1:
            raise ValueError("큐브 좌표가 기록된 HOME 구동 회차가 필요합니다")
        _check_identity(identities[0], binding, fingerprints)
        pose = plans[0]["pose"]
        stops = [row for row in rows[arm + 1:] if row["event"] in ("stopped", "random_motion_interrupted")
                 and row.get("stage") == "HOME"]
        if len(stops) == 1:
            stop = stops[0]

    if stop is None or any(row["event"] in random_record._ACTUATION_EVENTS
                           or row["event"] == "random_motion_interrupted"
                           or row.get("motor_output") is True for row in rows[rows.index(stop) + 1:]):
        raise ValueError("큐브 좌표 기록 이후 추가 구동이 있거나 정지 기록을 확인할 수 없습니다")
    when, = _numbers([stop["monotonic_s"]], 1, "Cube journal stop time")
    random_record._require_latest(journal, when, logs)
    random_path.targets(pose, offset)
    return list(pose)


def load(height_from, cube_from, record):
    """Return HOME settings, obstacle pose, the driver hashes, and expected profile."""
    driver = CONFIG / "driver.joints.yaml"
    speeds = CONFIG / "driver-speeds.json"
    mapping = CONFIG / "robot.v1.json"
    camera = CONFIG / "camera.json"
    alignment = Path(p2_alignment.__file__).resolve()
    config = json.loads(mapping.read_bytes())
    binding = config["commissioning"]
    settings_yaml = read_yaml(driver)
    expected = validate_config_pair(driver, speeds)
    hashes = {p: direct.digest(p) for p in (driver, speeds, mapping)}
    if (config["calibrated"] is not True or binding["rig_id"] != "team9-lab-rig"
            or binding["driver_config_sha256"] != hashes[driver]
            or expected["sha256"] != hashes[driver] or expected["profile"] != "baseline"
            or expected["publish_hz"] != 20.):
        raise ValueError("HOME 복귀에 등록된 로봇과 20 Hz 기준 드라이버 설정이 필요합니다")
    for joint in JOINTS:
        row = config["joints"][joint]
        if (row["sign"] != 1 or row["offset_rad"] != 0
                or [row["min_rad"], row["max_rad"]] != settings_yaml["limit_rad"][joint]):
            raise ValueError(f"HOME 실측 관절 매핑과 다른 설정 {joint}")

    folder, survey = height_source(height_from)
    source = survey["settings"]
    if (survey.get("status") != "survey_measured" or survey.get("survey_home") is not True
            or source.get("survey") is not True):
        raise ValueError("HOME 복귀가 기록된 빈 판 측정 회차가 필요합니다")
    home_zip = Path(source["home_zip"]).resolve(strict=True)
    if cube_from is not None:
        hashes.update({p: direct.digest(p) for p in (camera, alignment)})
        if binding["camera_config_sha256"] != hashes[camera]:
            raise ValueError("등록된 카메라 설정 불일치")
        p2_alignment.require_camera(hashes[camera])
    fingerprints = {p.name: value for p, value in hashes.items()}
    fingerprints["home_zip"] = direct.digest(home_zip)
    _check_identity(survey["identity"], binding, fingerprints)
    if cube_from is None:
        settings = dict(home_zip=str(home_zip), home_rad=_read_home(home_zip, config))
        record("home_calibration", height_from=str(folder), settings=settings,
               hashes=fingerprints, geometry_enabled=False)
        return settings, None, hashes, expected

    offset = list(_numbers(source["offset_mm"], 2, "Height survey offset"))
    tip, measured, error = _numbers([survey["survey_pose"]["model"]["tip_mm"],
                                    survey["measured_tip_mm"], survey["measured_error_mm"]],
                                   3, "Height survey")
    if (measured < 5. or not 0. <= error <= 25.
            or abs(tip - measured - error) > .001 or math.hypot(*offset) > MAX_OFFSET_MM):
        raise ValueError("HOME 복귀가 기록된 유효한 빈 판 높이 측정 회차가 필요합니다")
    # The early HOME plan logs the commissioning identity before the archive
    # hashes are attached. For those logs the archive comes from the survey.
    cube_fingerprints = dict(fingerprints)
    if Path(cube_from).name.startswith("random_loop_"):
        del cube_fingerprints["home_zip"]
    pose = _cube_pose(cube_from, binding, cube_fingerprints, offset)
    settings = dict(home_zip=str(home_zip), offset_mm=offset, height_error_mm=error)
    record("home_calibration", height_from=str(folder), cube_from=str(cube_from),
           settings=settings, pose=pose, hashes=fingerprints)
    return settings, pose, hashes, expected
