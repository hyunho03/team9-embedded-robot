"""열린 집게로 PREGRASP, 수직 후퇴, READY에서 새 큐브 인식을 반복합니다."""
import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import signal
import sys
import tempfile
import time

import pick_cycle as pick
import pick_motion as motion
import pose_cycle as cycle
import random_motion
import random_path
import random_record
from random_vision import CAMERA_XY_OFFSET_MM, RandomVision
import ruler
from robot_io import RobotIO

SCHEMA = "random_pregrasp_v2"
APP = Path(__file__).resolve().parent


def serve():
    # The driver interpreter does not have the policy or MuJoCo dependencies.
    from direct_plan import APP as policy_app, PolicyRunner
    from policy_runner import emit
    import random_retreat
    import random_screen

    runner = PolicyRunner(policy_app / "motion_001")
    try:
        engine = ruler.Engine(runner)
        departure = None
        emit(dict(schema=SCHEMA, pid=os.getpid()))
        for line in sys.stdin:
            req = json.loads(line)
            try:
                if req["op"] == "approach":
                    result = random_path.plan(engine, req["start"], req["settings"], req["board_pose"],
                                              start_command=req.get("start_command"))
                elif req["op"] == "retreat":
                    t0 = time.monotonic()
                    result = random_retreat.plan(engine, req["start"], req["start_command"],
                                                 req["settings"], req["board_pose"],
                                                 to_home=req.get("to_home", False))
                    result["retreat_planning_s"] = time.monotonic() - t0
                elif req["op"] in ("back_ready", "home"):
                    plan_return = random_retreat.plan_home if req["op"] == "home" else random_retreat.plan_ready
                    result = plan_return(engine, req["start"], req["start_command"],
                                         req["settings"], req["board_pose"])
                    departure = None
                    if result["screen"]["departure_rows"]:
                        cube, _ = random_path.targets(req["board_pose"], req["settings"]["offset_mm"])
                        departure = random_screen.Departure(engine, req["start"], cube,
                                                            req["settings"]["height_error_mm"])
                elif req["op"] == "departure" and departure is not None:
                    result = departure.cleared(req["joints"])
                elif req["op"] == "pose":
                    result = pick.teach.geometry(runner.env, req["joints"])
                    if "cube" in req:
                        result["jaw_heading"] = random_screen.jaw_heading(engine, req["joints"], req["cube"])
                else:
                    raise ValueError("알 수 없는 계획 요청입니다")
                emit(dict(seq=req["seq"], result=result))
            except (ValueError, RuntimeError) as exc:
                emit(dict(seq=req["seq"], rejected=str(exc)))
    finally:
        runner.env.close()


class Planner(ruler.Planner):
    def cleared(self, joints):
        # The normal planner timeout is unsuitable in a 50 ms send period.
        self.seq += 1
        reply = self.child.request(dict(seq=self.seq, op="departure", joints=joints), timeout=.020)
        if reply.get("seq") != self.seq or type(reply.get("result")) is not bool:
            raise RuntimeError(reply.get("rejected", "복귀 출발 여유 응답 오류"))
        return reply["result"]

    def __enter__(self):
        # Load policy and geometry while the driver and first camera frame prepare.
        self.child = ruler.JsonProcess(self.interpreter, str(Path(__file__).resolve()), "--planner")
        self._ready = False
        self._pending_retreat = None
        self._startup_deadline = time.monotonic() + 90.
        return self

    def ensure_ready(self):
        if self._ready:
            return
        timeout = self._startup_deadline - time.monotonic()
        if self.child.receive(timeout) != dict(schema=SCHEMA, pid=self.child.proc.pid):
            raise RuntimeError("랜덤 접근 계획기 응답 불일치")
        self._ready = True

    def request(self, **data):
        if self._pending_retreat is not None:
            raise RuntimeError("후퇴 계획 응답을 먼저 확인해야 합니다")
        self.ensure_ready()
        return super().request(**data)

    def start_retreat(self, binding, request):
        """Queue one calculation in the existing policy process. No robot I/O."""
        self.ensure_ready()
        self.check()
        if self._pending_retreat is not None or request["op"] != "retreat" or request["to_home"]:
            raise RuntimeError("열린 집게의 READY 후퇴 한 건만 미리 계산할 수 있습니다")
        self.seq += 1
        payload = json.dumps(dict(seq=self.seq, **request), allow_nan=False)
        self._pending_retreat = (binding, payload, time.monotonic()+30.)
        self.child.proc.stdin.write(payload+"\n")
        self.child.proc.stdin.flush()

    def finish_retreat(self, binding, request):
        """Consume the queued reply once, including when new feedback supersedes it."""
        if self._pending_retreat is None:
            raise RuntimeError("대기 중인 후퇴 계획이 없습니다")
        expected, payload, deadline = self._pending_retreat
        reply = self.child.receive(max(0., deadline-time.monotonic()))
        self._pending_retreat = None
        original = json.loads(payload)
        seq = original.pop("seq")
        measured = original.pop("start")
        if (reply.get("seq") != seq or expected != binding
                or original != {key: value for key, value in request.items() if key != "start"}):
            raise RuntimeError("후퇴 사전 계산 회차 또는 유지 명령·큐브·보정 기록 불일치")
        if measured != request["start"]:
            return None  # A different measured start must get its own complete screen.
        if "rejected" in reply:
            raise ValueError(reply["rejected"])
        return reply["result"]


def height_source(folder):
    if folder is not None:
        return folder.resolve(), pick.load_session(folder)
    # A survey supplies the rig calibration, never the cube pose or a trajectory.
    files = sorted(pick.LOGS.glob("pick_*/session.json"), key=lambda p: p.stat().st_mtime_ns,
                   reverse=True)
    for file in files:
        try:
            survey = pick.load_session(file.parent)
        except (ValueError, OSError):
            continue
        if (survey.get("status") == "survey_measured" and survey.get("survey_home") is True
                and survey["settings"].get("survey") is True):
            return file.parent, survey
    raise ValueError("HOME 복귀가 기록된 빈 판 높이 회차가 없습니다. --height-from 기록 폴더를 확인하세요")


def calibration(args, signatures, identity):
    folder, survey = height_source(args.height_from)
    source = survey["settings"]
    settings = dict(offset_mm=args.offset, z_mm=args.z_mm, height_error_mm=survey["measured_error_mm"])
    for key in ("home_zip", "ready_zip"):
        archive = Path(source[key]).resolve(strict=True)
        settings[key] = str(archive)
        signatures[archive] = ruler.signature(archive)
        identity["hashes"][key] = cycle.direct.digest(archive)
    for name in ("pick_cycle", "pick_motion", "pick_path", "pick_clearance", "pick_carry", "pose_cycle"):
        path = APP / (name + ".py")
        signatures[path] = ruler.signature(path)
        identity["hashes"][name] = cycle.direct.digest(path)
    # The previous board-target installation keeps its matching pick/carry
    # pair. Apply its normal survey verification against the known old hooks.
    survey_identity = identity
    if (identity["hashes"]["pick_cycle"] ==
            "741c38d23eab9a66ddc56f57ad369fb9f786870352d3bb4729d244110e2fbd06"
            and survey["identity"]["hashes"]["pick_path"] ==
            "b695a4cffdaae3b1b97fbafaada1c30e1fe7c510789306bf06f017720d30a1b3"):
        if survey.get("survey_home") is not True:
            raise ValueError("이전 버전의 높이 기록은 HOME 복귀 완료가 필요합니다")
        survey_identity = dict(identity, hashes=dict(
            identity["hashes"],
            pick_path="b695a4cffdaae3b1b97fbafaada1c30e1fe7c510789306bf06f017720d30a1b3",
            pick_clearance="bf1fda8750cde6d8f7f02f80b40d58966d6ab67b61f8d89c9cbc4e1863aa4600"))
    pick.verify_height_source(survey, survey_identity, settings)
    if not -5 <= args.z_mm <= 5 or not math.hypot(*args.offset) <= ruler.MAX_OFFSET_MM:
        raise ValueError("XY 보정 또는 Z 미세 조정 범위 초과")
    print(f"높이 기록 {folder.name} | 높이차 {settings['height_error_mm']:.3f} mm "
          f"| 접근 보정 {ruler.pair(args.offset)} mm | Z {args.z_mm:+.1f} mm")
    return folder, settings


def camera(folder, record):
    runtime = Path(os.environ["POLICY_PYTHON"]).parents[2]
    return RandomVision(str(runtime / "vision/bin/python"), pick.CONFIG / "camera.json", folder, record)


def position(vision):
    print("카메라에서 정지한 큐브 한 개를 찾습니다.", flush=True)
    pose = vision.snapshot("before")
    raw = vision.raw_pose
    print(f"카메라 원본 X {1000*raw[0]:.2f} mm, Y {1000*raw[1]:+.2f} mm "
          f"| 카메라 보정 {ruler.pair(CAMERA_XY_OFFSET_MM)} mm")
    print(f"보정 후 작업판 X {1000*pose[0]:.2f} mm, Y {1000*pose[1]:+.2f} mm, "
          f"회전 {math.degrees(pose[2]):+.2f}°", flush=True)
    if extrapolated(pose):
        print("P2 실측 구간 밖입니다. 기존 보정식을 확장 적용하므로 위치 오차가 커질 수 있습니다.")
    return pose


def extrapolated(pose):
    return not (.277 <= pose[0] <= .320 and abs(pose[1]) <= .008)


class Loop:
    """One policy process, camera and driver. No command at a prompt or on exit."""

    def __init__(self, robot, planner, profile, gid, signatures, base, journal, stack):
        self.robot, self.planner, self.profile = robot, planner, profile
        self.gid, self.signatures = gid, signatures
        self.base, self.journal, self.stack = base, journal, stack
        self.vision = None

    def check(self):
        self.planner.check()
        if ruler.endpoint(self.robot) != self.gid:
            raise RuntimeError("드라이버 교체 감지")

    def before_arm(self):
        self.check()
        # The in-memory plan does not reread files while streaming motor targets.
        for path, original in self.signatures.items():
            if ruler.signature(path) != original:
                raise RuntimeError(f"실행 중 파일 변경 감지 {path.name}")

    def stationary(self, anchor=None):
        sample = pick.stationary(self.robot, self.check)
        stamps = [stamp for stamp, _ in sample["samples"]]
        if max(b-a for a, b in zip(stamps, stamps[1:])) > self.robot.max_age * 1e9:
            raise RuntimeError("정지 자세 피드백 간격 초과")
        if anchor is not None:
            cycle.near(sample["joints_rad"], anchor, .005, "정지 후 자세 변화")
        return sample

    def approve(self, token, message, record):
        return pick.terminal_prompt(f"{message} {token} 입력, Enter 종료 > ",
                                    record, expected=token) == token

    def _retreat_binding(self, source):
        folder = source["folder"]
        return (folder, source["feedback_stamp_ns"], self.gid, ruler.signature(folder/"session.json"))

    def _return_request(self, source, op, start, origin, to_home):
        return dict(op=op, start=start, start_command=list(origin), to_home=to_home,
                    settings=self.base["settings"], board_pose=source["board_pose"])

    def retreat(self, source, execute, *, to_home=False):
        record = self.journal
        recovery = source.get("resume_ready", False)
        destination = "HOME" if to_home else "READY"
        sample = self.stationary(None if recovery else source["stopped"])
        if sample["samples"][-1][0] <= source["feedback_stamp_ns"]:
            raise ValueError("정지 기록 이후의 새 관절값이 필요합니다")
        start = sample["joints_rad"]
        random_motion.require_open(start)
        pose = source["board_pose"]
        print(f"복귀 기준 {source['folder'].name} | 큐브 {ruler.pair([v*1000 for v in pose[:2]])} mm "
              f"| 열림 실측 {start[-1]:.5f} rad", flush=True)
        if recovery:
            # stop() held a measured pose. Never reapply the failed target.
            for i, (current, old) in enumerate(zip(start, source["stopped"], strict=True)):
                if abs(current-old) > (.015 if i in (1, 2) else .005):
                    raise ValueError(f"중단 후 {cycle.JOINTS[i]} 변위 초과. {destination} 복귀 취소")
            origin = start[:5] + [cycle.opening_goal(start, False)]
            print("정지 후 실측 rad", [round(x, 6) for x in start])
            print(f"현재 실측에서 {destination} 복귀만 계산합니다. 이전 후퇴 명령은 반복하지 않습니다.", flush=True)
        else:
            origin = source["command"]
            if "prefetch" not in source:
                print(f"수직 후퇴와 {destination} 복귀 경로 계산 중. 승인 전에는 움직이지 않습니다.", flush=True)
        op = ("home" if to_home else "back_ready") if recovery else "retreat"
        request = self._return_request(source, op, start, origin, to_home)
        wait_start = time.monotonic()
        plan = None
        if "prefetch" in source:
            plan = self.planner.finish_retreat(self._retreat_binding(source), request)
            if plan is None:
                record("retreat_replan", reason="new_measured_start", start=start)
                print("정지 실측이 달라져 현재 관절값으로 후퇴 경로를 다시 계산합니다.", flush=True)
        prefetched = plan is not None
        if not prefetched:
            plan = self.planner.request(**request)
        expected = ([] if recovery else ["RETREAT"]) + ["HOME" if to_home else "BACK_READY"]
        if [leg["name"] for leg in plan["legs"]] != expected:
            raise ValueError(f"{destination} 복귀 경로 불일치")
        validation_start = time.monotonic()
        random_motion.validate(plan, start, origin, self.robot, self.profile)
        validated = time.monotonic()
        pick.show(plan)
        timing = {}
        if op == "retreat" and not to_home:
            compute_s = plan["retreat_planning_s"] + (validated - validation_start)
            wait_s = validated - wait_start
            timing.update(planning_s=compute_s, wait_s=wait_s, prefetched=prefetched)
            method = "사전 계산 사용" if prefetched else "현재 자세로 계산"
            print(f"복귀 경로 계산·검사 {compute_s:.2f}초 | {method} | 추가 대기 {wait_s:.2f}초")
        departing = plan["screen"].get("departure_rows", 0)
        if departing:
            leg = plan["legs"][0]
            print(f"{destination} 복귀 초반 모델 상승 {leg['lead_mm']:.1f} mm. "
                  "첫 명령부터 어깨·팔꿈치 추종 보정 및 집게 높이 감시.")
        event = "home_return_plan" if to_home else "ready_recovery_plan" if recovery else "retreat_plan"
        record(event, source=str(source["folder"]), pose=pose, start=start,
               origin=origin, rise_mm=plan["rise_mm"], screen=plan["screen"], **timing)
        if not recovery:
            print(f"열림 유지, 모델 기준 수직 상승 {plan['rise_mm']:.1f} mm 후 {destination} 복귀.")
        if not execute:
            print("무구동 복귀 경로 확인 완료.")
            return None
        print("팔·큐브·드라이버·토크가 그대로이고 큐브가 판에 놓여 양쪽 패드와 떨어진 경우만 진행하세요.")
        if recovery:
            print("양쪽 집게가 큐브 윗면보다 완전히 높고 복귀 경로가 비었는지 확인하세요.")
        token = "HOME" if to_home else "READY" if recovery else "RETREAT"
        if "prefetch" in source:
            elapsed = time.monotonic()-source["stopped_at"]
            record("retreat_prompt", stopped_to_prompt_s=elapsed)
            print(f"PREGRASP 정지 후 RETREAT 입력 대기까지 {elapsed:.2f}초", flush=True)
        if not self.approve(token, "복귀 경로·정지 수단 확인 후", record):
            return None
        self.before_arm()
        if "prefetch" in source and self._retreat_binding(source) != source["prefetch"]:
            raise RuntimeError("정지 회차 변경. 후퇴 취소")
        current = ruler.session.fresh_start(self.robot, time.monotonic()+1.)
        cycle.direct.validate_start_unchanged(start, current)
        random_motion.require_open(current)
        claim = random_record.claim_ready if recovery else random_record.claim
        claim(source, record.stream.name)
        record(event.removesuffix("_plan")+"_approved", source=str(source["folder"]))
        stopped, command = random_motion.run(self.robot, plan, self.check, record,
                                             cleared=self.planner.cleared if departing else None)
        print(f"{destination} 도착. 자동 이동 없음. 토크 유지 중.", flush=True)
        return dict(stopped=stopped, command=command)

    def _picture(self, folder, record, q):
        # Failure to photograph a stationary pose must never request more motion.
        try:
            row = self.vision.stopped_photo()
            measured = self.robot.read(timeout=.25)
            t = time.monotonic()-self.robot.feedback_age()
            dt_ms = (t-row["stamp_monotonic_s"])*1000.
            drift = max(abs(a-b) for a,b in zip(measured, q, strict=True))
            sync = dict(matched=abs(dt_ms) <= 100 and drift <= .005, feedback_minus_frame_ms=dt_ms,
                        feedback_stamp_ns=self.robot.feedback_stamp(), joints_rad=measured,
                        anchor_error_rad=drift)
            ruler.save(folder/"open_sync.json", sync)
            record("stopped_photo", **sync)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            print(f"정지 사진 확인 실패. 관절 기록은 유지합니다. {exc}", file=sys.stderr)
            record("photo_error", reason=str(exc))
            self.vision.close()
            self.vision = None

    def approach(self, folder, record, ready, execute, *, started_at):
        data = dict(self.base)
        def save(status):
            data["status"] = status
            ruler.save(folder/"session.json", data)
            record("session", status=status)

        if self.vision is None:
            self.vision = self.stack.enter_context(camera(folder, record))
        self.vision.begin(folder, record)
        vision = self.vision
        # The camera's first fresh 15-frame window overlaps the encoder sample.
        data["start"] = self.stationary(ready["stopped"] if ready else None)
        try:
            pose = position(vision)
            cube, target = random_path.targets(pose, data["settings"]["offset_mm"])
        except (ValueError, TimeoutError) as exc:
            vision.pause()
            save("not_detected")
            raise ObservationError(str(exc)) from exc
        data.update(raw_board_pose_m_rad=vision.raw_pose, board_pose_m_rad=pose,
                    p2_extrapolated=extrapolated(pose), from_ready=ready is not None)
        start = data["start"]["joints_rad"]
        save("detected")
        origin = ready["command"] if ready else None
        self.planner.ensure_ready()
        t0 = time.monotonic()
        data["before_planning_s"] = t0 - started_at
        try:
            plan = self.planner.request(op="approach", start=start, settings=data["settings"],
                                        board_pose=pose, start_command=origin)
        except ValueError as exc:
            vision.pause()
            save("no_path")
            raise ObservationError(str(exc)) from exc
        stages = ["PREGRASP"] if ready else ["READY", "PREGRASP"]
        if (plan["board_pose"] != pose or plan["cube_model_pose"] != cube
                or plan["target_model_xy"] != target or [leg["name"] for leg in plan["legs"]] != stages):
            raise ValueError("인식 좌표 또는 접근 구간 불일치")
        if ready:
            random_motion.validate(plan, start, origin, self.robot, self.profile)
        else:
            motion.validate(plan, "approach", start, self.robot, self.profile)
        data["planning_s"] = time.monotonic()-t0
        data["plan"] = {k:v for k,v in plan.items() if k != "legs"}
        data["goals_rad"] = {leg["name"]: leg["goal"] for leg in plan["legs"]}
        pick.show(plan)
        heading = plan["jaw_heading"]
        wrist = heading["wrist_roll_rad"]
        delta = math.degrees(wrist - plan["ready"][4])
        print(f"큐브 회전 {math.degrees(pose[2]):+.2f}° | READY 대비 손목 회전 {delta:+.2f}° "
              f"| 손목 목표 {wrist:.5f} rad | 큐브 면 정렬 오차 예측 {heading['face_error_deg']:+.2f}°")
        if plan["pad_setback_mm"] > 0.:
            print(f"회전한 큐브와 간격 확보를 위해 고정 패드 쪽으로 집게 위치를 "
                  f"{plan['pad_setback_mm']:.2f} mm 조정합니다.")
        counts = plan["screen"].get("approach_checks")
        if counts is not None:
            print(f"충돌 검사 빠른 판정 {counts['fast']}개, 정밀 판정 {counts['exact']}개, "
                  f"기존 결과 재사용 {counts['cached']}개")
        print(f"경로 계산·검사 {data['planning_s']:.2f}초. 열린 집게로 PREGRASP 정지.")
        if not execute:
            save("checked")
            print("무구동 경로 확인 완료.")
            return None
        data["approach_prompt_s"] = time.monotonic() - started_at
        print(f"APPROACH 대기까지 {data['approach_prompt_s']:.2f}초 "
              f"(경로 계산 전 준비·인식 {data['before_planning_s']:.2f}초).", flush=True)
        save("planned")
        if not self.approve("APPROACH", "큐브 좌표·빈 집게·작업 영역·정지 수단 확인 후", record):
            save("cancelled")
            return None
        try:
            data["recheck_m_rad"] = vision.recheck(pose)
            data["raw_recheck_m_rad"] = vision.raw_pose
            random_path.targets(data["recheck_m_rad"], data["settings"]["offset_mm"])
        except (ValueError, TimeoutError) as exc:
            save("observation_changed")
            raise ObservationError(str(exc)) from exc
        finally:
            vision.pause()
        self.before_arm()
        save("approaching")
        run = random_motion.run if ready else motion.run
        stopped, command = run(self.robot, plan, self.check, record)
        stopped_at = time.monotonic()
        feedback_stamp = self.robot.feedback_stamp()
        data.update(stopped_rad=stopped, last_command_rad=command)
        save("stopped")
        print("PREGRASP 정지. 토크 유지 중. 손을 넣지 말고 영역 밖에서 확인하세요.", flush=True)
        sample = self.stationary(stopped)
        data["pregrasp"] = sample
        save("pregrasp_saved")
        model = self.planner.request(op="pose", joints=sample["joints_rad"], cube=cube)
        sample["model"] = model
        sample["estimated_tip_mm"] = model["tip_mm"] - data["settings"]["height_error_mm"]
        print("정지 실측 6축 rad", [round(x, 6) for x in sample["joints_rad"]])
        print(f"손목 실측 {sample['joints_rad'][4]:.5f} rad | 관절값 기준 큐브 면 정렬 오차 추정 "
              f"{model['jaw_heading']['face_error_deg']:+.2f}°")
        print(f"높이차 반영 집게 최하단 추정 {sample['estimated_tip_mm']:.2f} mm")
        save("pregrasp")
        source = dict(folder=folder, board_pose=pose, stopped=stopped, command=command,
                      feedback_stamp_ns=feedback_stamp, stopped_at=stopped_at)
        random_motion.require_open(sample["joints_rad"])
        source["prefetch"] = self._retreat_binding(source)
        self.planner.start_retreat(source["prefetch"], self._return_request(
            source, "retreat", sample["joints_rad"], command, False))
        print("정지 사진과 추가 실측 중에 복귀 경로를 미리 계산합니다. RETREAT 승인 전에는 움직이지 않습니다.",
              flush=True)
        self._picture(folder, record, sample["joints_rad"])
        return source

    def run(self, source, execute, *, started_at=None):
        if started_at is None:
            started_at = time.monotonic()
        ready = None
        while True:
            if source is not None:
                ready = self.retreat(source, execute)
                if ready is None:
                    return
                source = None
                print("작업 영역 밖에서 안전하게 큐브를 옮길 수 있을 때만 위치를 변경하세요. "
                      "토크 해제·드라이버 재시작·팔 이동 시 종료하세요.")
            if ready:
                if not self.approve("NEXT", "큐브 1개·사람과 도구의 영역 이탈 확인 후 새로 인식하려면",
                                    self.journal):
                    return
                started_at = time.monotonic()
            folder = Path(tempfile.mkdtemp(prefix="random_pregrasp_", dir=pick.LOGS))
            print("회차 폴더", folder, flush=True)
            self.journal("approach_folder", folder=str(folder))
            with (folder/"events.jsonl").open("a", encoding="utf8") as stream:
                record = ruler.TrialJournal(stream)
                try:
                    source = self.approach(folder, record, ready, execute, started_at=started_at)
                except ObservationError as exc:
                    record("observation_rejected", reason=str(exc))
                    if not ready:
                        raise
                    print(f"READY 유지. 구동하지 않았습니다. {exc}")
                    continue
                except BaseException as exc:
                    cycle.log_abort(record, "aborted", exc)
                    raise
            if source is None:
                return


class ObservationError(ValueError):
    """No motor commands have been issued for this attempt."""


def trial(args, folder, record, *, started_at=None):
    os.environ["JETSON_CUBE_DRIVER_CONFIG"] = str(pick.CONFIG / "driver.joints.yaml")
    if args.detect_only:
        ruler.align.require_camera(cycle.direct.digest(pick.CONFIG / "camera.json"))
        with camera(folder, record) as vision:
            vision.begin(folder, record)
            pose = position(vision)
            try:
                random_path.targets(pose, args.offset)
            except ValueError as exc:
                print(f"인식 성공, 접근 조건 불일치. {exc}")
            else:
                print("작업판 좌표가 범위 안입니다. 손목 정렬과 경로는 접근 계획에서 확인합니다.")
        print("인식만 완료. 로봇 연결·경로 계산·구동 없음.")
        return
    resume = None
    if args.to_home:
        kind, selected = random_record.choose_return(pick.LOGS)
        print(f"HOME 단독 복귀 | 최근 구동 {selected.name} | 새 촬영·인식 없음", flush=True)
        if kind == "interrupted":
            args.resume_ready = selected
        else:
            args.resume_pregrasp = str(selected)
    if args.resume_ready or args.resume_pregrasp:
        if args.resume_ready:
            resume = random_record.interrupted_pregrasp(args.resume_ready, logs=pick.LOGS)
        else:
            resume = random_record.find_source(pick.LOGS, None if args.resume_pregrasp == "latest"
                                               else args.resume_pregrasp)
        prior = json.loads((resume/"session.json").read_bytes())
        args.height_from = pick.session_path(Path(prior["height_from"])).parent
        args.offset = prior["settings"]["offset_mm"]
        args.z_mm = prior["settings"]["z_mm"]
    signatures, hashes, expected, identity = ruler.preflight(record)
    source, settings = calibration(args, signatures, identity)
    modules = ("random_pregrasp.py", "random_path.py", "random_motion.py", "random_retreat.py",
               "random_screen.py", "random_clearance.py", "random_record.py", "random_vision.py")
    if not args.to_home:
        modules += ("random_live_pose.py", "session_vision.py", "vision/live_pose.py",
                    "vision/advanced_new.yaml", "vision/week07_vision_control/models/advanced_new.pt")
    for relative in modules:
        path = APP / relative
        signatures[path] = ruler.signature(path)
    with ExitStack() as stack:
        planner = stack.enter_context(Planner(os.environ["POLICY_PYTHON"]))
        # Only a fresh HOME approach needs a camera. Keep all recovery and
        # return routes camera-free until a subsequent NEXT is approved.
        vision = None
        if not args.to_home and resume is None:
            vision = stack.enter_context(camera(folder, record))
            vision.prefetch()
        robot = stack.enter_context(RobotIO(pick.CONFIG/"robot.v1.json", enable_motion=args.execute))
        profile = cycle.direct.verify_driver(robot, hashes, expected, record)
        gid = ruler.endpoint(robot)
        if args.execute:
            if profile.get("fix4_settled_hold") is not True:
                raise ValueError("정착 유지 지원 드라이버 필요")
            robot.prepare_settled_hold()
        base = dict(schema=SCHEMA, height_from=str(source), settings=settings, identity=identity,
                    camera_xy_offset_mm=CAMERA_XY_OFFSET_MM, driver_gid=gid.hex())
        anchor = None
        if args.resume_ready:
            anchor = random_record.load_interrupted(args.resume_ready, logs=pick.LOGS, identity=identity,
                                                    settings=settings, driver_gid=gid, height_from=source)
            anchor["resume_ready"] = True
        elif resume:
            anchor = random_record.load(resume, logs=pick.LOGS, identity=identity, settings=settings,
                                        gid=gid, height_from=source)
        loop = Loop(robot, planner, profile, gid, signatures, base, record, stack)
        loop.vision = vision
        if args.to_home:
            loop.retreat(anchor, args.execute, to_home=True)
            return
        loop.run(anchor, args.execute, started_at=started_at)


def main(argv=None):
    started_at = time.monotonic()
    if (sys.argv[1:] if argv is None else argv) == ["--planner"]:
        return serve()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--detect-only", action="store_true", help="카메라로 좌표만 읽기")
    mode.add_argument("--check-live", action="store_true", help="현재 자세와 인식 결과로 경로만 확인")
    mode.add_argument("--execute", action="store_true", help="APPROACH, RETREAT, NEXT 순서로 반복")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--to-home", action="store_true",
                        help="최근 열린 집게 기록에서 저장 HOME으로만 복귀하고 종료")
    resume.add_argument("--resume-pregrasp", nargs="?", const="latest", metavar="FOLDER",
                        help="마지막 PREGRASP 기록으로 열린 집게 후퇴부터 시작")
    resume.add_argument("--resume-ready", type=Path, metavar="LOOP",
                        help="RETREAT 정착 실패 회차에서 READY 복귀만 재개한 뒤 NEXT 대기")
    parser.add_argument("--height-from", type=Path, help="기본값은 HOME 복귀 완료된 최신 빈 판 측정 폴더")
    parser.add_argument("--offset", type=float, nargs=2, metavar=("X", "Y"),
                        help="빈 판 측정과 같은 작업판 XY 보정 mm, 기본 10 0")
    parser.add_argument("--z-mm", type=float, help="높이 미세 조정 mm, 기본 +3")
    args = parser.parse_args(argv)
    if (args.to_home or args.resume_ready or args.resume_pregrasp is not None) and (args.resume_pregrasp == "" or args.detect_only
            or args.height_from is not None or args.offset is not None or args.z_mm is not None):
        parser.error("후퇴 재개는 저장된 보정으로만 실행합니다. --execute 또는 --check-live를 사용하세요")
    if args.offset is None:
        args.offset = [10., 0.]
    if args.z_mm is None:
        args.z_mm = 3.
    if not os.environ.get("POLICY_PYTHON") or (args.execute and not sys.stdin.isatty()):
        parser.error("jetson.sh driver-python 필요. 구동은 대화형 터미널에서만 가능합니다")
    import fcntl
    pick.LOGS.mkdir(exist_ok=True)
    with (pick.LOGS / ".trial.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prefix = "random_pregrasp_" if args.detect_only else "random_loop_"
        folder = Path(tempfile.mkdtemp(prefix=prefix, dir=pick.LOGS))
        print("세션 폴더", folder, flush=True)
        with (folder / "events.jsonl").open("a", encoding="utf8") as stream:
            record = ruler.TrialJournal(stream)
            try:
                trial(args, folder, record, started_at=started_at)
            except BaseException as exc:
                cycle.log_abort(record, "aborted", exc)
                raise
            finally:
                if args.execute:
                    print("세션 종료. 실제 정지·토크 상태를 확인하세요. 자동 복귀하지 않습니다.")


def cli(argv=None):
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, interrupt)
    try:
        main(argv)
    except (KeyboardInterrupt, EOFError):
        sys.exit(130)
    except Exception as exc:
        action = "HOME 복귀" if "--to-home" in (sys.argv[1:] if argv is None else argv) else "랜덤 접근"
        sys.exit(f"{action} 중단: {exc}")


if __name__ == "__main__":
    cli()
