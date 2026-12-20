"""Run a recorded field trial using the local JetsonCube configuration."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from threading import Thread
import time

from motion_stage import STAGES


ROOT = Path(__file__).resolve().parents[1]
DIRECT_STAGES = ("direct-check", "direct-hover")
TERMINAL_REASONS = {
    "direct-check": {"direct_dry_run"},
    "direct-hover": {"direct_hover_reached"},
    "prepare": {"ready_pose_reached"},
    "approach": {"before_closing"},
    "lift": {"before_carry"},
    "full": {"terminal_target_reached"},
}


def save_attempt(directory, report):
    staged = directory / ".attempt.json.tmp"
    staged.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staged.replace(directory / "attempt.json")


def stop_process(process, sig):
    if process.poll() is None:
        process.send_signal(sig)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    return process.returncode


def copy_errors(pipe, transcript):
    """Retain diagnostics while leaving the child's stdin/stdout on the terminal."""
    with pipe, transcript.open("wb", buffering=0) as output:
        while data := pipe.read1(8192):
            output.write(data)
            try:
                sys.stderr.buffer.write(data)
                sys.stderr.buffer.flush()
            except (BrokenPipeError, AttributeError):
                pass


def motion_result(directory):
    logs = sorted(directory.glob("*.jsonl"))
    if len(logs) != 1:
        return None
    terminal = None
    with logs[0].open(encoding="utf-8") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue  # Keep earlier complete rows after an interrupted write.
            if event.get("event") in {"aborted", "finished"}:
                terminal = {key: event[key] for key in ("event", "reason", "error_type", "last_event",
                            "hold_acknowledged", "post_motion_recording_complete", "trial_elapsed_s")
                            if key in event}
    return terminal


def archive_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def observe(evaluation=False):
    observation = {"outcome": "unscored", "failure_stage": None, "miss_base_mm": None, "note": None}
    try:
        prompt = ("현장 결과 (s=목표 영역에 완전히 놓이고 해제 후 2초 유지, f=실패, Enter=미판정) > "
                  if evaluation else "현장 결과 (s=단계 목표 달성, f=실패, Enter=미판정) > ")
        choice = input(prompt).strip().lower()
        observation["outcome"] = {"s": "success", "f": "failure"}.get(choice, "unscored")
        if choice == "f":
            observation["failure_stage"] = input("실패 구간 (선택) > ").strip() or None
            miss = input("빗나감 mm (실제 그리퍼 - 목표, 로봇 기준 +X +Y, 예: 5 -3, 모르면 Enter) > ").split()
            if miss:
                try:
                    delta_x, delta_y = map(float, miss)
                    if not all(map(math.isfinite, (delta_x, delta_y))):
                        raise ValueError()
                    observation["miss_base_mm"] = {"dx": delta_x, "dy": delta_y}
                except ValueError:
                    print("빗나감 값은 유한한 숫자 두 개여야 합니다. 필요하면 아래 메모에 남기세요.", file=sys.stderr)
        observation["note"] = input("현장 메모 또는 영상 파일명 (선택) > ").strip() or None
    except (EOFError, KeyboardInterrupt):
        pass
    return observation


def configuration_snapshot(config):
    paths = {
        "driver_config": "driver.joints.yaml", "driver_speeds": "driver-speeds.json",
        "robot": "robot.v1.json", "calibration": "camera.json",
        "camera_receipt": "camera.checked.json", "preparation": "preparation.json",
    }
    return {key: {"path": str(config / name),
                  "sha256": archive_sha256(config / name) if (config / name).is_file() else None}
            for key, name in paths.items()}


def coordinator_command(launcher, files, config, motion, stage, speed, evaluation, *, elbow_correction=False):
    if type(elbow_correction) is not bool or (elbow_correction and stage not in DIRECT_STAGES):
        raise ValueError("Elbow correction is restricted to direct-check and direct-hover")
    if stage in DIRECT_STAGES:
        if speed != "half" or evaluation:
            raise ValueError("Direct approach supports only the checked half-speed hover")
        return [*launcher, "driver-python", "direct_run.py", "--log-dir", str(motion),
                *(["--elbow-correction"] if elbow_correction else []),
                *(["--execute"] if stage == "direct-hover" else [])]
    mode = "prepare" if stage == "prepare" else "drive"
    args = [*launcher, mode, *files, "--driver-speeds", str(config / "driver-speeds.json"),
            "--preparation", str(config / "preparation.json"), "--log-dir", str(motion)]
    if mode == "prepare":
        return args
    args.extend(["--until", stage])
    if speed == "half":
        args.append("--half-speed")
        if stage == "full":
            args.extend(["--duration", "120"])
    if evaluation:
        args.append("--evaluation")
    return args


def completed_motion(report):
    terminal = report.get("coordinator_result") or {}
    if (report["drive_exit"] != 0 or report["recorder_exit"] != 0
            or terminal.get("event") != "finished"
            or terminal.get("reason") not in TERMINAL_REASONS[report["stage"]]):
        return False
    if not report["evaluation"]:
        return True
    elapsed = terminal.get("trial_elapsed_s")
    return (terminal.get("post_motion_recording_complete") is True
            and isinstance(elapsed, (int, float)) and 0 <= elapsed <= 30)


def evaluation_outcome(report):
    observation = report["observation"]["outcome"]
    if report["status"] != "completed" or observation == "failure":
        return "failed"
    return "passed" if observation == "success" else "unscored"


def execute(root, directory, report, *, interrupted, lock_fd):
    config = root / "config"
    launcher = ["bash", str(root / "jetson.sh")]
    robot = config / "robot.v1.json"
    calibration = config / "camera.json"
    ready = directory / ".recorder-ready"
    motion = directory / "motion"
    motion.mkdir()
    report["coordinator_started"] = False
    rig_id = json.loads(robot.read_text(encoding="utf-8"))["commissioning"]["rig_id"]
    files = ["--robot-config", str(robot), "--calibration", str(calibration)]
    drive_args = coordinator_command(launcher, files, config, motion, report["stage"],
                                     report["speed"], report["evaluation"],
                                     elbow_correction=report.get("elbow_correction", False))

    with (directory / "recorder.log").open("wb") as transcript:
        recorder = subprocess.Popen(
            [*launcher, "record", *files, "--rig-id", rig_id, "--duration", "300",
             "--output", str(directory), "--trial-log-dir", str(motion), "--single-trial", "--ready-file", str(ready)],
            cwd=root, stdin=subprocess.DEVNULL, stdout=transcript, stderr=subprocess.STDOUT, start_new_session=True,
        )
        drive = None
        diagnostics = None
        try:
            deadline = time.monotonic() + 20
            while not ready.is_file() and recorder.poll() is None and not interrupted():
                if time.monotonic() >= deadline:
                    raise RuntimeError("No fresh ROS feedback reached the recorder within 20 seconds")
                time.sleep(.1)
            if interrupted():
                return
            if recorder.poll() is not None:
                raise RuntimeError("Recorder stopped before the trial. See recorder.log")
            env = None
            if report["stage"] in DIRECT_STAGES:
                env = dict(os.environ, VISION_PYTHON=str(root/".runtime/vision/bin/python"),
                           JETSON_CUBE_DRIVER_CONFIG=str(config/"driver.joints.yaml"))
            drive = subprocess.Popen(drive_args, cwd=root, env=env, stderr=subprocess.PIPE, start_new_session=True,
                                     pass_fds=(lock_fd,))
            report["coordinator_started"] = True
            diagnostics = Thread(target=copy_errors, args=(drive.stderr, directory / "drive.log"), daemon=True)
            diagnostics.start()
            while drive.poll() is None and not interrupted():
                if recorder.poll() is not None:
                    raise RuntimeError("Recorder stopped during the trial. See recorder.log")
                time.sleep(.1)
        finally:
            if drive is not None:
                report["drive_exit"] = stop_process(drive, signal.SIGTERM)
            report["recorder_exit"] = stop_process(recorder, signal.SIGINT)
            if diagnostics is not None:
                diagnostics.join(timeout=2)
            report["coordinator_result"] = motion_result(motion)
            archives = sorted(directory.glob("field_*.zip"))
            report["field_archives"] = [path.name for path in archives]
            report["field_archive_sha256"] = {path.name: archive_sha256(path) for path in archives}


def run_trial(stage, *, speed="half", evaluation=False, root=ROOT, elbow_correction=False):
    import fcntl

    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    started = datetime.now(timezone.utc)
    directory = Path(tempfile.mkdtemp(prefix=f"trial_{stage}_{started:%Y%m%dT%H%M%S}_", dir=logs)).resolve()
    scale = None if stage == "prepare" or stage in DIRECT_STAGES else (2 if speed == "half" else 1)
    report = {"started_utc": started.isoformat(), "stage": stage, "speed": None if stage == "prepare" else speed,
              "evaluation": evaluation, "hardware_time_scale": scale,
              "status": "running", "coordinator_started": False, "drive_exit": None, "recorder_exit": None,
              "observation": {"outcome": "unscored"}}
    if stage in DIRECT_STAGES:
        report["elbow_correction"] = elbow_correction
        report["candidate"] = "fix4"
        report["direct_speed_fraction"] = .5
        report["motor_output_requested"] = stage == "direct-hover"
    save_attempt(directory, report)
    print(f"회차 로그 {directory}", flush=True)

    stop_signal = None

    def handle_stop(signum, _frame):
        nonlocal stop_signal
        stop_signal = signum

    handlers = {sig: signal.signal(sig, handle_stop) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        if elbow_correction and stage not in DIRECT_STAGES:
            raise ValueError("Only direct stages support elbow correction")
        if evaluation and (stage != "full" or speed != "normal"):
            raise ValueError("--evaluation requires trial full --speed normal")
        if not sys.stdin.isatty():
            raise RuntimeError("Run the trial in an interactive terminal so the start prompt can be confirmed")
        with (logs / ".trial.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Another field trial is already running from this JetsonCube directory") from error
            report["configuration"] = configuration_snapshot(root / "config")
            if stage in DIRECT_STAGES:
                profile = root / "app/direct_profile.json"
                report["configuration"]["direct_profile"] = dict(path=str(profile), sha256=archive_sha256(profile))
            snapshot_dir = directory / "config"
            snapshot_dir.mkdir()
            for settings in report["configuration"].values():
                source = Path(settings["path"])
                if settings["sha256"] is not None:
                    dest = snapshot_dir / source.name
                    dest.write_bytes(source.read_bytes())
                    if archive_sha256(dest) != settings["sha256"]:
                        raise RuntimeError("Configuration changed while starting the recorder")
            gpu = root / ".runtime" / "vision" / "gpu-verified.json"
            if gpu.is_file():
                (directory / "environment.json").write_bytes(gpu.read_bytes())
            save_attempt(directory, report)
            execute(root, directory, report, interrupted=lambda: stop_signal is not None, lock_fd=lock.fileno())
            report["status"] = "completed" if completed_motion(report) else "failed"
            if report["status"] != "completed":
                report["error"] = ((report.get("coordinator_result") or {}).get("reason")
                                   or "Trial incomplete. See drive.log and recorder.log")
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        report["status"] = "failed"
        report["error"] = str(error)
        print(error, file=sys.stderr)
    finally:
        if stop_signal is not None:
            report.update(status="interrupted", signal=signal.Signals(stop_signal).name)
        report["ended_utc"] = datetime.now(timezone.utc).isoformat()
        save_attempt(directory, report)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)

    if report.get("error"):
        print(f"중단 사유 {report['error']}", file=sys.stderr, flush=True)
    if stage != "direct-check" and report.get("coordinator_started") and sys.stdin.isatty() and stop_signal in (None, signal.SIGINT):
        report["observation"] = observe(evaluation)
        save_attempt(directory, report)
    if evaluation:
        report["evaluation_result"] = evaluation_outcome(report)
        save_attempt(directory, report)
        print(f"30초 평가 {report['evaluation_result']}", flush=True)
    print(f"실행 상태 {report['status']} · 현장 관찰 {report['observation']['outcome']} · {directory}", flush=True)
    if stop_signal is not None:
        return 128 + int(stop_signal)
    accepted = report["evaluation_result"] == "passed" if evaluation else report["status"] == "completed"
    return 0 if accepted else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", *STAGES, *DIRECT_STAGES))
    parser.add_argument("--speed", choices=("half", "normal"), default="half",
                        help="Policy speed. Preparation uses the registered route speed.")
    parser.add_argument("--evaluation", action="store_true", help="Enforce 30 seconds for full normal-speed trials")
    parser.add_argument("--elbow-correction", action="store_true",
                        help="Opt in to the fix4 open-hover settlement correction")
    args = parser.parse_args(argv)
    return run_trial(args.stage, speed=args.speed, evaluation=args.evaluation,
                     elbow_correction=args.elbow_correction)


if __name__ == "__main__":
    sys.exit(main())
