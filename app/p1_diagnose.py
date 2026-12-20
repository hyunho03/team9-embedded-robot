"""Read-only fix7 direct-check diagnostics. No ROS, camera or motor interface."""
import argparse
import json
import math
import os
from pathlib import Path

import direct_run
import p2_alignment as alignment
from robot_io import JOINTS, RobotIO, _numbers

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def last_trial():
    files = (ROOT / "logs").glob("fix7_*/trial_*/attempt.json")
    for path in sorted(files, key=lambda p: p.stat().st_mtime_ns, reverse=True):
        attempt = json.loads(path.read_text())
        if attempt["status"] not in ("unused", "waiting"):
            return path.parent
    raise ValueError("완료 또는 중단된 회차가 없습니다.")


def observation(events):
    wait = None
    for row in events:
        if row["event"] == "camera_wait":
            wait = row["reason"]
        elif row["event"] == "camera_snapshot":
            if not row["valid"] or row["calibration_status"] != "registered" or row["inference_device"] != "cuda:0":
                raise ValueError("등록된 GPU 관측 필요")
            return _numbers([row[k] for k in ("x_m", "y_m", "yaw_rad")], 3, "cube"), row
    raise ValueError(f"안정 관측 없음. 마지막 대기 사유 {wait}")


def feedback(events, stamp, age):
    samples = []
    for row in events:
        if row["stream"] != "feedback" or not row["valid"] or row["issues"]:
            raise ValueError("무구동 피드백 외의 기록 또는 오류 발견")
        if 0 <= stamp - row["receipt_monotonic_ns"] / 1e9 <= age:
            samples.append(_numbers(row["model_rad"], 6, "feedback"))
    if len(samples) < 2 or any(max(axis)-min(axis) > direct_run.START_TOLERANCE for axis in zip(*samples)):
        raise ValueError("관측 직전 안정된 관절 기록 부족")
    return samples[-1], len(samples)


class Limits:
    """Only the pure joint range checks from RobotIO, without a node."""
    validate_target = RobotIO.validate_target
    _to_driver = RobotIO._to_driver

    def __init__(self, config):
        keys = ("sign", "offset_rad", "min_rad", "max_rad", "max_step_rad")
        self.joints = [tuple(config["joints"][name][k] for k in keys) for name in JOINTS]


def simulate(start, pose, config, profile):
    os.environ["MUJOCO_GL"] = "disable"
    import numpy as np
    import direct_plan as dp

    limits = Limits(config)
    direct_run.validate_measured_start(start, limits)
    runner = dp.PolicyRunner(dp.APP / "motion_001")
    env = runner.env
    try:
        env.initial_joint_positions = np.array(start)
        env.reset(seed=0, options={"cube_pose": np.array(pose)})
        static, _, _ = dp.clearance(env, {"start": np.array([start])}, *env.joint_ranges.T)
        plan = dp.plan(dict(start_rad=start, pose=pose, fix6=True, elbow_correction=True), runner)
        _, goal, summary = direct_run.validate_plan(plan, start, limits, profile, True)
        if (summary.get("stage") != "open_hover" or summary.get("fix6") is not True
                or summary.get("speed_fraction") != direct_run.SPEED_FRACTION):
            raise ValueError("fix7 상공 경로 형식 불일치")
        return dict(static_floor_mm=round(static*1000, 3), startup_floor_mm=summary["startup_board_mm"],
                    cube_gap_mm=summary["min_cube_clearance_mm"], duration_s=summary["nominal_s"],
                    simulated_screen=alignment.motion_screen(summary, start, goal))
    finally:
        env.close()


def diagnose(trial, compare):
    attempt = json.loads((trial / "attempt.json").read_text())
    print(attempt["trial_id"], attempt["status"], attempt.get("reason", ""))
    if (attempt["stage"] != "direct-check" or attempt["motor_output_requested"] is not False
            or attempt["status"] not in ("aborted", "completed")):
        raise ValueError("종료된 무구동 검사만 지원합니다.")
    events = list(rows(trial / "motion/direct.jsonl"))
    raw, frame = observation(events)
    x, y, yaw = raw
    print(f"원시 X {1000*x:.3f} mm, Y {1000*y:+.3f} mm, yaw {math.degrees(yaw):+.3f}°")
    session = list(rows(trial.parent / "session.jsonl"))
    ready = next(r for r in session if r["event"] == "session_ready")
    hashes = ready["config_sha256"]
    alignment.require_camera(hashes["config/camera.json"])
    try:
        model = alignment.to_model(raw)
    except ValueError as error:
        print("원시 입력 거절", error)
        for name, excess, unit in (("X", max(.277-x, x-.320)*1000, "mm"),
                                   ("Y", (abs(y)-.008)*1000, "mm"),
                                   ("yaw", math.degrees(abs(yaw)-math.radians(3)), "°")):
            if excess > 0:
                print(f"{name} 한도 초과 {excess:.3f} {unit}")
        if not compare:
            return
        # Only compare a separate hypothetical pose. Never replace a measured frame.
        model = alignment.to_model([x, y, 0.])
        print("가상 비교에만 yaw 0° 가정")
    for row in events:
        if row["event"] == "p2_alignment_screen":
            print("기존 경로 검사", json.dumps(row, ensure_ascii=False))
            return
    if not compare:
        return
    if frame["trial_id"] != attempt["trial_id"] or not session[0].get("p2_align"):
        raise ValueError("보정 세션 또는 회차 불일치")
    for name in ("config/camera.json", "config/robot.v1.json", "config/driver-speeds.json",
                 "config/driver.joints.yaml", "app/direct_profile.json", "app/motion_001/policy.npz"):
        if direct_run.digest(ROOT / name) != hashes[name]:
            raise ValueError(f"기록 당시 설정과 불일치 {name}")
    config = json.loads((ROOT / "config/robot.v1.json").read_text())
    profile = next(r["profile"] for r in session if r["event"] == "driver_profile")
    field = trial / attempt["recorder_session_id"]
    if tuple(json.loads((field / "metadata.json").read_text())["joint_names"]) != JOINTS:
        raise ValueError("기록 관절 순서 불일치")
    start, count = feedback(rows(field / "events.jsonl"), frame["monotonic_s"], config["max_feedback_age_s"])
    print(f"관측 직전 피드백 {count}개 사용. 가상 모델 입력 (m, m, rad)", model)
    print("시뮬레이션 전용. 실제 자세 변경 경로 및 실물 이동 승인과 무관합니다.")
    virtual = list(start)
    virtual[JOINTS.index("wrist_flex")] -= .15
    for label, joints in (("기록 자세", start), ("가상 자세 (wrist_flex −0.15 rad)", virtual)):
        print(label, flush=True)
        try:
            print(json.dumps(simulate(joints, model, config, profile), ensure_ascii=False, allow_nan=False))
        except ValueError as error:
            print("모델 경로 거절", error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", nargs="?", type=Path)
    parser.add_argument("--compare", action="store_true", help="출발 자세 두 가지를 가상 비교")
    args = parser.parse_args()
    try:
        diagnose(args.trial or last_trial(), args.compare)
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        raise SystemExit(f"진단 중단 | {exc or '필수 세션 기록 누락'}") from exc
