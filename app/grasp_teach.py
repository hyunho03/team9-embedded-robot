"""Read-only two-Enter teaching after HOVER, LOWER or entirely manual.

No motor publisher, torque service, trajectory execution or automatic return.
The policy interpreter only reconstructs geometry from recorded joint angles.
"""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import shutil
import subprocess
import sys
import tempfile
import time

import pose_cycle as cycle
import ruler
from robot_io import JOINTS, RobotIO, _numbers


FRAME_STAGES = ("mark", "hover", "lower", "open", "contact")


def vision_command(folder):
    return ["bash", str(cycle.ROOT/"jetson.sh"), "vision", "teach_frame.py",
            "--out", str(folder.resolve())]


def capture_frame(robot, gid, folder, stage, anchor):
    """Capture only while stationary. Match host frame receipt to nearby joint feedback."""
    if stage not in FRAME_STAGES:
        raise ValueError("알 수 없는 프레임 구간")
    print(f"{stage} 정지 화면 촬영 중. 자세를 유지하세요.", flush=True)
    samples = []
    end = time.monotonic()+20.
    report = folder/f"{stage}.json"
    try:
        with subprocess.Popen(vision_command(folder)+["--stage", stage, "--capture-only"]) as child:
            try:
                while child.poll() is None:
                    if time.monotonic() > end:
                        raise TimeoutError("카메라 응답 시간 초과")
                    q = robot.read(timeout=.25)
                    robot._check_graph(0)
                    if ruler.endpoint(robot) != gid:
                        raise RuntimeError("촬영 중 드라이버 교체")
                    stamp = robot.feedback_stamp()
                    if not samples or samples[-1][1] != stamp:
                        received = time.monotonic_ns()-round(robot.feedback_age()*1e9)
                        samples.append((received, stamp, list(q)))
                    time.sleep(.015)
            finally:
                if child.poll() is None:
                    child.kill()
        row = json.loads(report.read_bytes())
        frame_ns = row.get("frame_monotonic_ns")
        if type(frame_ns) is not int or not samples or row.get("stage") != stage:
            raise ValueError(row.get("error", "카메라 시각 또는 피드백 누락"))
        t, stamp, joints = min(samples, key=lambda sample: abs(sample[0]-frame_ns))
        delta = (t-frame_ns)/1e6
        drift = max(abs(a-b) for a, b in zip(joints, anchor, strict=True))
        sync = dict(frame_monotonic_ns=frame_ns, feedback_stamp_ns=stamp, joints_rad=joints,
                    feedback_minus_frame_ms=delta, anchor_error_rad=drift,
                    matched=abs(delta) <= 100 and drift <= .02)
        ruler.save(folder/f"{stage}_sync.json", sync)
        print(f"{stage} 화면 저장. 피드백 시차 {delta:+.1f} ms, 자세 일치 {sync['matched']}")
    except (OSError, ValueError, TimeoutError) as exc:
        print(f"{stage} 프레임 연결 실패. 관절 기록은 유지합니다. {exc}", file=sys.stderr)
        ruler.save(folder/f"{stage}_sync.json", dict(matched=False, error=str(exc)))


def collect_frames(data, output):
    """Run one inference process per session after both encoders have been saved."""
    folder = output.parent
    if not any((folder/f"{name}.json").is_file() for name in FRAME_STAGES):
        return
    try:
        subprocess.run(vision_command(folder)+["--analyze-saved"], timeout=120, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"일부 영상 분석 실패. 저장된 자료로 계속합니다. {exc}", file=sys.stderr)
    frames = {}
    for name in FRAME_STAGES:
        path = folder/f"{name}.json"
        if not path.is_file():
            continue
        try:
            row = json.loads(path.read_bytes())
            if row["stage"] != name:
                raise ValueError("촬영 단계 불일치")
            sync_path = folder/f"{name}_sync.json"
            row["sync"] = json.loads(sync_path.read_bytes()) if sync_path.exists() else {"matched": False}
            frames[name] = row
        except (OSError, KeyError, TypeError, ValueError) as exc:
            frames[name] = dict(status="error", error=str(exc))
    data["frames"] = frames
    ruler.save(output, data)


def vision_comparison(data, report):
    """Camera-plane residuals are advisory and never alter the robot commands."""
    xy = {}
    details = {}
    for stage, frame in data.get("frames", {}).items():
        sync = frame.get("sync", {})
        details[stage] = {"status": frame.get("status"), "used": False}
        if (frame.get("status") != "ok" or frame.get("cube_count") != 1
                or frame.get("calibration_status") != "registered" or frame.get("coordinate_frame") != "robot"
                or sync.get("matched") is not True or type(frame.get("frame_monotonic_ns")) is not int
                or sync.get("frame_monotonic_ns") != frame["frame_monotonic_ns"]):
            continue
        try:
            xy[stage] = _numbers(frame.get("board_xy_mm"), 2, "cube XY")
        except ValueError:
            continue
        details[stage].update(used=True, cube_xy_mm=xy[stage],
                              cube_minus_mark_mm=[a-b for a,b in zip(xy[stage], data["point_mm"])])
    if not details:
        return
    vision = report["vision"] = dict(stages=details, applied=False)
    if "open" in xy and "contact" in xy:
        vision["contact_minus_open_xy_mm"] = [a-b for a,b in zip(xy["contact"], xy["open"])]
    if "mark" not in xy:
        vision["warning"] = "유효한 기준 화면이 없어 영상 보정 후보를 보류합니다."
    elif any(math.dist(xy["mark"], other) > 2. for other in xy.values()):
        vision["warning"] = "프레임 간 큐브 중심 차이가 2 mm를 넘어 영상 보정 후보를 보류합니다."
    elif "pregrasp_candidate_xy_mm" in report:
        residual = details["mark"]["cube_minus_mark_mm"]
        candidate = [a-b for a,b in zip(report["pregrasp_candidate_xy_mm"], residual)]
        try:
            if math.hypot(*residual) > ruler.MAX_OFFSET_MM:
                raise ValueError("카메라와 표시점 차이가 보정 범위를 넘습니다.")
            ruler.coordinates(data["point_mm"], candidate)
        except ValueError as exc:
            vision["warning"] = str(exc)
        else:
            vision["camera_relative_candidate_xy_mm"] = candidate


def summarize(samples):
    """Require a half second of distinct stationary encoder samples after Enter."""
    stamps = [t for t, _ in samples]
    if (len(samples) < 10 or any(type(t) is not int or t <= 0 for t in stamps)
            or stamps[-1] - stamps[0] < 500_000_000
            or any(not 0 < b-a <= 250_000_000 for a, b in zip(stamps, stamps[1:]))):
        raise ValueError("0.5초 이상 연속된 새 피드백 필요")
    columns = list(zip(*[_numbers(q, 6, "feedback") for _, q in samples]))
    spans = [max(col)-min(col) for col in columns]
    if max(spans) > .02:
        raise ValueError(f"자세 흔들림 {max(spans):.4f} rad 초과")
    return dict(joints_rad=[median(col) for col in columns], span_rad=spans, samples=samples)


def difference(before, after):
    delta = {key: [b-a for a, b in zip(before[key], after[key], strict=True)]
             for key in ("joints_rad", "fixed_mm", "grasp_mm")}
    return dict(delta, tip_mm=after["tip_mm"]-before["tip_mm"])


def geometry(env, joints):
    """Board-frame coordinates and lowest jaw mesh, all in mm. No time integration."""
    import mujoco
    from fix7_geometry import landmarks

    sites = landmarks(env, joints)
    def board(key):
        x, y, z = sites[key]
        return [*ruler.align.model_to_board_xy(x, y), z-1000*env.surface_z]

    m, d = env.model, env.data
    d.qpos[env.joint_qpos_addresses] = joints
    mujoco.mj_forward(m, d)
    floor = d.geom_xpos[env._floor_geom_id, 2] + m.geom_size[env._floor_geom_id, 2]
    heights = []
    for i in env._fixed_geoms | env._moving_geoms:
        mesh = m.geom_dataid[i]
        if mesh < 0:
            raise ValueError("집게 메시 누락")
        start = m.mesh_vertadr[mesh]
        vertices = m.mesh_vert[start:start+m.mesh_vertnum[mesh]]
        heights.append((vertices @ d.geom_xmat[i].reshape(3, 3)[2]).min() + d.geom_xpos[i, 2])
    return dict(joints_rad=joints, grasp_mm=board("grasp"), fixed_mm=board("fixed"),
                moving_mm=board("moving"), tip_mm=float(1000*(min(heights)-floor)))


def manual_reference(runner, data):
    """Use the recorded READY seed and the same policy landmark without planning travel."""
    import numpy as np
    from make_route import captured_joints

    engine = ruler.Engine(runner)
    mapping = json.loads((cycle.CONFIG/"robot.v1.json").read_bytes())
    if cycle.direct.digest(cycle.CONFIG/"robot.v1.json") != data["identity"]["hashes"]["robot.v1.json"]:
        raise ValueError("기록 당시 관절 매핑과 다릅니다")
    archive = Path(data["ready_zip"])
    if cycle.direct.digest(archive) != data["ready_sha256"]:
        raise ValueError("READY 기록이 변경되었습니다")
    ready, _ = captured_joints(archive, mapping)
    q = np.asarray(cycle.reference(ready, engine.low, engine.high, "READY",
                                   data.get("approach_open_rad", ruler.OPEN)))
    cube, target = map(np.asarray, ruler.coordinates(data["point_mm"], data["offset_mm"]))
    runner.env.initial_joint_positions = q.copy()
    runner.env.reset(seed=0, options={"cube_pose": cube})
    for orientation, hover in cycle.approach_targets(engine, q, cube, target):
        if abs(hover[4]-q[4]) < math.pi/2:
            _, ref = cycle.teach_targets(engine, cube, target, orientation, hover)
            return ref
    raise ValueError("READY와 같은 손목 방향의 모델 기준점 없음")


def compare(data):
    from direct_plan import APP, PolicyRunner

    runner = PolicyRunner(APP/"motion_001")
    try:
        runner.env.reset(seed=0)
        ref = manual_reference(runner, data) if data.get("manual_only") else data["reference"]["joints_rad"]
        poses = {name: geometry(runner.env, data[name]["joints_rad"])
                 for name in ("hover", "lower", "open", "contact") if name in data}
        poses["reference"] = geometry(runner.env, ref)
    finally:
        runner.env.close()
    adjust = difference(poses["reference"], poses["open"])
    closing = difference(poses["open"], poses["contact"])
    report = dict(poses=poses, open_minus_policy=adjust, contact_minus_open=closing,
                  contact_minus_policy=difference(poses["reference"], poses["contact"]),
                  applied=False)
    for stage in ("hover", "lower"):
        if stage in poses:
            report["open_minus_"+stage] = difference(poses[stage], poses["open"])
            report["contact_minus_"+stage] = difference(poses[stage], poses["contact"])
    # Arm movement during closure is not a grasp correction. Never add jaw travel to XY.
    dx, dy = adjust["fixed_mm"][:2]
    candidate = [data["offset_mm"][0]+dx, data["offset_mm"][1]+dy]
    if closing["joints_rad"][-1] >= -.02:
        report["warning"] = "두 자세 저장 완료. 닫힘 변화가 0.02 rad 이하이거나 반대 방향이라 보정 후보를 보류합니다. 더 세게 조이지 마세요."
    elif math.dist(closing["fixed_mm"], (0., 0., 0.)) > 2.:
        report["warning"] = "닫는 중 고정 패드가 모델상 2 mm 넘게 이동했습니다. 팔 지지와 두 자세를 다시 확인하세요."
    elif math.hypot(dx, dy) > ruler.MAX_OFFSET_MM:
        report["warning"] = "모델과 수동 자세의 XY 차이가 커서 보정 후보를 보류합니다."
    else:
        try:
            ruler.coordinates(data["point_mm"], candidate)
        except ValueError as exc:
            report["warning"] = str(exc)
        else:
            report["pregrasp_candidate_xy_mm"] = candidate
    vision_comparison(data, report)
    return report


def source(path):
    events = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    if not events or events[-1]["event"] != "teach_stopped":
        raise ValueError("마지막 로그가 정상 종료한 교시 정지 기록이 아닙니다")
    plan, = [e for e in events if e["event"] == "cycle_plan"]
    config, = [e["identity"] for e in events if e["event"] == "initial_configuration"]
    route = plan["plan"]
    stages = tuple(leg["name"] for leg in route["legs"])
    if (route.get("teach_stop") is not True or plan["point"] != [280., 0.]
            or stages not in (cycle.HOVER_STAGES, cycle.TEACH_STAGES)
            or events[-1].get("stage", "LOWER") != stages[-1]):
        raise ValueError("교시 경로 불일치")
    q = list(_numbers(events[-1]["joints_rad"], 6, "정지 각도"))
    goal = route["legs"][-1]["goal"]
    cycle.near(q, goal, cycle.SETTLE_TOLERANCE, "기록된 "+stages[-1])
    data = dict(schema="grasp_teach_v1", source_log=str(path), joint_names=list(JOINTS),
                identity=config, point_mm=plan["point"], offset_mm=plan["offset"],
                approach_open_rad=goal[-1], powered_stop=stages[-1].lower(),
                reference=dict(joints_rad=route["pregrasp_ref"], model_only=True), motor_output=False)
    data[data["powered_stop"]] = dict(joints_rad=q, feedback_stamp_ns=events[-1]["feedback_stamp_ns"])
    return data


def capture(robot, gid, message):
    def check():
        robot._check_graph(0)
        if ruler.endpoint(robot) != gid:
            raise RuntimeError("기록 도중 드라이버 교체")

    while True:
        if ruler.session.prompt(message) != "":
            raise KeyboardInterrupt
        check()
        samples = []
        end = time.monotonic()+2.
        while len(samples) < 10 or samples[-1][0]-samples[0][0] < 500_000_000:
            q = ruler.session.fresh_start(robot, end)
            robot.validate_target(q)
            samples.append((robot.feedback_stamp(), list(q)))
            check()
        try:
            result = summarize(samples)
        except ValueError as exc:
            print(f"{exc}. 기록 보류. 정지 상태에서 다시 측정하거나 Ctrl+C로 종료하세요.")
            continue
        print("실측 중앙값 rad", [round(x, 5) for x in result["joints_rad"]])
        return result


def record_pair(path, output, *, manual_ready=None, frames=False):
    if manual_ready is None:
        data = source(path)
        print("사용한 교시 정지 로그", path, "보정 mm", data["offset_mm"])
        if frames:
            folder = path.with_suffix(".frames")
            for stage in ("mark", data["powered_stop"]):
                for suffix in (".json", ".jpg", "_sync.json"):
                    original = folder/(stage+suffix)
                    if original.is_file():
                        shutil.copy2(original, output.parent/original.name)
    else:
        data = dict(schema="grasp_teach_v1", manual_only=True, motor_output=False,
                    ready_zip=str(manual_ready.resolve()), ready_sha256=cycle.direct.digest(manual_ready),
                    approach_open_rad=cycle.APPROACH_OPEN,
                    joint_names=list(JOINTS), point_mm=[280., 0.], offset_mm=list(cycle.TEACH_OFFSET_MM))
        print("수동 교시 전용. HOME·LOWER 이동 없음. 비교용 보정 mm", data["offset_mm"])
    print("읽기 전용. 이 프로그램은 토크를 제어하거나 해제 상태를 감지하지 않습니다.")
    print("팔과 집게를 기계적으로 지지하고 구동을 차단한 뒤 현장에서 토크 해제를 확인하세요.")
    if ruler.session.prompt("예기치 않은 재구동 방지와 토크 해제를 확인한 경우 OFF 입력 > ") != "OFF":
        raise KeyboardInterrupt
    os.environ["JETSON_CUBE_DRIVER_CONFIG"] = str(cycle.CONFIG/"driver.joints.yaml")
    silent = lambda *_args, **_kwargs: None
    _, hashes, expected, identity = ruler.preflight(silent)
    if manual_ready is not None:
        data["identity"] = identity
    elif identity != data["identity"]:
        raise ValueError("LOWER 기록과 현재 장비 설정 불일치")
    with RobotIO(cycle.CONFIG/"robot.v1.json", enable_motion=False) as robot:
        cycle.direct.verify_driver(robot, hashes, expected, silent)
        gid = ruler.endpoint(robot)
        print("판의 (280, 0) mm 표시 위에 25 mm 큐브 중심을 맞추세요. 큐브를 들어 올리지 마세요.")
        if frames and not (output.parent/"mark.jpg").exists():
            if ruler.session.prompt("큐브가 가리지 않는 기준 화면을 준비한 뒤 Enter > "):
                raise KeyboardInterrupt
            anchor = ruler.session.fresh_start(robot, time.monotonic()+1.)
            capture_frame(robot, gid, output.parent, "mark", anchor)
        data["open"] = capture(robot, gid, "① 큐브를 아직 조이지 않은 닫기 직전 자세에서 Enter > ")
        ruler.save(output, data)
        print(f"첫 자세 저장 완료. 집게 {data['open']['joints_rad'][-1]:.4f} rad")
        if frames:
            capture_frame(robot, gid, output.parent, "open", data["open"]["joints_rad"])
        data["contact"] = capture(robot, gid, "② 팔 위치 유지, 양 패드가 큐브에 가볍게 닿으면 Enter > ")
        ruler.save(output, data)
        if frames:
            capture_frame(robot, gid, output.parent, "contact", data["contact"]["joints_rad"])
    print("두 자세 저장 완료. 토크 재인가 및 자동 복귀 없음.")
    return data


def display(report):
    for stage in ("hover", "lower"):
        if stage in report["poses"]:
            print(f"토크 해제 전 {stage.upper()} 6축 rad", report["poses"][stage]["joints_rad"])
            print("접촉 자세 − 토크 해제 전 고정 패드 ΔXYZ mm",
                  [round(x, 2) for x in report["contact_minus_"+stage]["fixed_mm"]])
    for label, key in (("수동 열린 자세 − 정책 닫기 직전", "open_minus_policy"),
                       ("수동 접촉 − 수동 열린 자세", "contact_minus_open")):
        change = report[key]
        print(label, "6축 rad", [round(x, 5) for x in change["joints_rad"]])
        print("고정 패드 ΔXYZ mm", [round(x, 2) for x in change["fixed_mm"]],
              "최하단 ΔZ mm", round(change["tip_mm"], 2))
    print("위치와 높이는 실측 관절각 기반 모델 추정치입니다. 파지력과 실물 높이는 측정하지 않습니다.")
    if "warning" in report:
        print(report["warning"])
    else:
        print("닫기 직전 전용 XY 보정 후보 mm", ruler.pair(report["pregrasp_candidate_xy_mm"]),
              "자동 적용 안 함. HOVER 보정과 구분하세요.")
    vision = report.get("vision", {})
    for stage, item in vision.get("stages", {}).items():
        if item["used"]:
            print(stage, "카메라 큐브 XY mm", ruler.pair(item["cube_xy_mm"]),
                  "표시점 대비 mm", ruler.pair(item["cube_minus_mark_mm"]))
        else:
            print(stage, "영상 좌표 제외", item["status"])
    if "warning" in vision:
        print(vision["warning"])
    if "camera_relative_candidate_xy_mm" in vision:
        print("영상 기준 닫기 직전 XY 보정 후보 mm", ruler.pair(vision["camera_relative_candidate_xy_mm"]),
              "단일 화면 참고용. 자동 적용 안 함.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--log", type=Path, help="완료된 교시 정지 JSONL. 기본값은 가장 최근 pose_cycle 로그")
    parser.add_argument("--frames", action="store_true", help="정지 화면을 함께 기록하고 전체 회차를 한 번에 분석")
    modes.add_argument("--manual-ready", type=Path, metavar="READY_ZIP",
                       help="무구동 두 자세 수동 기록. LOWER 로그 없이 READY ZIP으로 모델 기준 계산")
    modes.add_argument("--report", type=Path, help="기존 기록을 policy 환경에서 다시 비교")
    modes.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(compare(json.load(sys.stdin)), allow_nan=False))
        return
    if args.report:
        display(compare(json.loads(args.report.read_bytes())))
        return
    import fcntl
    if not os.environ.get("POLICY_PYTHON") or not sys.stdin.isatty():
        parser.error("기록에는 driver-python 및 대화형 터미널 필요")
    logs = cycle.ROOT/"logs"
    with (logs/".trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.log
        if args.manual_ready is None and path is None:
            path = max(logs.glob("pose_cycle_*.jsonl"), key=lambda p: p.stat().st_mtime_ns, default=None)
            if path is None:
                raise ValueError("완료된 교시 정지 기록이 없으면 --manual-ready READY_ZIP 사용")
        folder = Path(tempfile.mkdtemp(prefix="grasp_teach_", dir=logs))
        output = folder/"pair.json"
        print("저장 경로", output)
        data = record_pair(path, output, manual_ready=args.manual_ready, frames=args.frames)
    if args.frames:
        print("저장된 회차 프레임을 분석합니다. 모터 출력 없음.")
        collect_frames(data, output)
    result = subprocess.run([os.environ["POLICY_PYTHON"], "-B", str(Path(__file__).resolve()), "--worker"],
                            input=json.dumps(data, allow_nan=False), text=True, capture_output=True, timeout=60)
    if result.returncode:
        raise RuntimeError(f"측정값 보존됨. 비교 실패 {result.stderr.strip()}")
    data["comparison"] = json.loads(result.stdout)
    ruler.save(output, data)
    display(data["comparison"])
    print("결과", output)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("기록 중단. 자동 동작 없음.")
    except Exception as exc:
        sys.exit(f"교시 기록 중단 {exc}")
