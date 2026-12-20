"""Read and record a registered cube pose using the existing Jetson vision runtime."""

import argparse
import base64
import json
import os
from pathlib import Path
import select
import socket
import stat
import time

from direct_run import validate_cube_unchanged
from robot_io import _numbers
from run_jetson import JsonProcess
from session_vision import SessionVision


CAMERA_XY_OFFSET_MM = (-1.07, -5.37)
_MAX_REPLY = 16 * 1024 * 1024


def _standby_address():
    return Path("/tmp") / f"jetsoncube-vision-{os.getuid()}" / "vision.sock"


def _require_private(path):
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(f"카메라 대기 소켓 폴더의 소유자와 권한을 확인하세요: {path}")


def _file_identity(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _check_assets(assets):
    for path, identity in assets.items():
        if _file_identity(path) != identity:
            raise ValueError(f"카메라 대기 중 변경된 파일 {path.name}. 대기 프로세스를 다시 시작하세요")


def _message(stream, limit):
    line = stream.readline(limit + 1)
    if not line:
        raise EOFError
    if len(line) > limit or not line.endswith(b"\n"):
        raise ValueError("카메라 대기 메시지 길이 오류")
    row = json.loads(line)
    if not isinstance(row, dict):
        raise ValueError("카메라 대기 메시지 형식 오류")
    return row


class _StandbyConnection:
    def __init__(self, address):
        self.photo = None
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.socket.settimeout(1.)
            self.socket.connect(str(address))
            self.stream = self.socket.makefile("rb")
        except BaseException:
            self.socket.close()
            raise

    def request(self, op, timeout, **fields):
        self.socket.settimeout(timeout)
        try:
            data = json.dumps(dict(op=op, **fields), allow_nan=False).encode("utf8")
            self.socket.sendall(data + b"\n")
            reply = _message(self.stream, _MAX_REPLY)
        except (EOFError, OSError) as exc:
            raise RuntimeError("카메라 대기 프로세스에 연결할 수 없습니다") from exc
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["result"]

    def receive(self, timeout):
        if self.photo is not None:
            photo, self.photo = self.photo, None
            return photo
        return self.request("frame", timeout+0.5, wait=min(timeout, 15.))

    def close(self):
        self.stream.close()
        self.socket.close()


class _CameraProcess(JsonProcess):
    def _read(self):
        # Retain only the most recent replies while the operator waits to approve.
        self.lines.maxsize = 2
        super()._read()


class _BoardSessionVision(SessionVision):
    paused = False

    def start(self, timeout=60., *, standby=True):
        if self._started:
            raise RuntimeError("Vision session already started")
        self._started = True
        if standby and hasattr(os, "getuid") and (address := _standby_address()).exists():
            _require_private(address.parent)
            self._process = _StandbyConnection(address)
            try:
                row = self._process.request("attach", timeout, camera=str(Path(self._camera).resolve()))
                self._validate_source(row)
                self.paused = True
                return dict(row, standby=True)
            except BaseException:
                self.close()
                raise
        self._process = _CameraProcess(
            self._interpreter, "random_live_pose.py", "--calibration", self._camera
        )
        try:
            row = self._process.receive(timeout)
            self.check()
            self._validate_source(row)
            return {
                "pid": self._process.proc.pid,
                "calibration_status": row["calibration_status"],
                "inference_device": row["inference_device"],
                "stamp_monotonic_s": row["stamp_monotonic_s"],
            }
        except BaseException:
            self.close()
            raise

    def control(self, command):
        self.check()
        if isinstance(self._process, _StandbyConnection):
            reply = self._process.request(command.lower(), 6.)
            if command == "PHOTO":
                self._process.photo = reply
            return
        self._process.proc.stdin.write(command+"\n")
        self._process.proc.stdin.flush()

    def pause(self):
        if self.paused:
            return
        self.control("PAUSE")
        if isinstance(self._process, _StandbyConnection):
            self.paused = True
            return
        deadline = time.monotonic()+3.
        while (remaining := deadline-time.monotonic()) > 0:
            if self._process.receive(remaining).get("paused") is True:
                self.paused = True
                return
        raise TimeoutError("카메라 추론 일시 정지 실패")

    def resume(self):
        if self.paused:
            self.control("RESUME")
            self.paused = False

    def check(self):
        if isinstance(self._process, _StandbyConnection):
            self._process.request("check", 1.)
        else:
            super().check()

    def approved_frame(self, trial_id, timeout):
        # The detector has continued updating its 15-frame stability window
        # during planning. Require a new exposure after approval, never a queued frame.
        earliest = time.monotonic()
        deadline = earliest + timeout
        while (remaining := deadline-time.monotonic()) > 0:
            row = self._process.receive(remaining)
            self.check()
            self._validate_source(row)
            if row.get("read_started_monotonic_s", 0.) < earliest:
                continue
            stamp = row["stamp_monotonic_s"]
            if (row.get("valid") and self._last_request_at <= row["window_start_monotonic_s"] <= stamp
                    and 0. <= time.monotonic()-stamp <= .5 and row.get("image_jpeg_b64")):
                return dict(row, trial_id=trial_id)
            if not row.get("valid"):
                raise ValueError(f"승인 후 큐브 위치 불안정 ({row.get('reason')}). 새로 인식하세요.")
        raise TimeoutError("승인 후 최신 카메라 화면 없음")


class RandomVision:
    """Keep one camera process for planning and the approval recheck."""

    def __init__(self, interpreter, camera, folder, record):
        self._vision = _BoardSessionVision(interpreter, camera)
        self._folder = Path(folder)
        self._record = record
        self.raw_pose = None
        self._requested_at = None

    def __enter__(self):
        try:
            metadata = self._vision.start()
            self._record("camera_ready", **metadata)
            if metadata.get("standby"):
                print(f"대기 중인 YOLO 재사용 (PID {metadata['pid']})", flush=True)
        except BaseException:
            self._vision.close()
            raise
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._vision.close()

    def check(self):
        self._vision.check()

    def prefetch(self):
        """Start the first fresh window while the ROS connection is discovered."""
        if self._requested_at is None:
            self._requested_at = time.monotonic()
            self._vision.resume()

    def begin(self, folder, record):
        self._folder = Path(folder)
        self._record = record
        self.prefetch()

    def pause(self):
        self._vision.pause()

    def stopped_photo(self):
        if not self._vision.paused:
            raise RuntimeError("정지 사진은 추론 대기 중에만 촬영합니다")
        self._vision.control("PHOTO")
        row = self._vision._process.receive(5.)
        self._vision._validate_source(row)
        if row.get("stopped_frame") is not True:
            raise ValueError("정지 사진 응답 불일치")
        self._store(row, "open")
        return row

    def _store(self, row, basename):
        evidence = base64.b64decode(row.pop("image_jpeg_b64"), validate=True)
        if not (evidence.startswith(b"\xff\xd8") and evidence.endswith(b"\xff\xd9")):
            raise ValueError("Invalid camera JPEG evidence")
        image = self._folder/f"{basename}.jpg"
        metadata = self._folder/f"{basename}.json"
        image.write_bytes(evidence)
        row["image"] = image.name
        metadata.write_text(json.dumps(row, allow_nan=False, ensure_ascii=False, indent=2)+"\n",
                            encoding="utf-8")

    def snapshot(self, name, *, timeout=15.):
        """Return a fresh, stable board pose in metres and radians."""
        if name not in ("before", "recheck"):
            raise ValueError("Unknown cube observation stage")
        if name == "recheck":
            row = self._vision.approved_frame(self._folder.name, timeout)
        else:
            requested = self._requested_at or time.monotonic()
            self._requested_at = None
            row = self._vision.snapshot(self._folder.name, requested, timeout, self._record)
        if row.get("frame_id") != "base_link" or row.get("trial_id") != self._folder.name:
            raise ValueError("Camera output frame or session does not match the experiment")
        raw = list(_numbers([row["x_m"], row["y_m"], row["yaw_rad"]], 3, "Detected cube pose"))
        self.raw_pose = raw
        x_mm = round(raw[0]*1000 + CAMERA_XY_OFFSET_MM[0], 9)
        y_mm = round(raw[1]*1000 + CAMERA_XY_OFFSET_MM[1], 9)
        pose = [x_mm / 1000, y_mm / 1000, raw[2]]
        row["raw_board_pose"] = raw
        row["board_pose"] = pose
        row["camera_xy_offset_mm"] = CAMERA_XY_OFFSET_MM
        self._store(row, "camera_"+name)
        self._record("camera_snapshot", stage=name, **row)
        if not (270. <= x_mm <= 330. and -60. <= y_mm <= 60.):
            raise ValueError(f"카메라 원본 ({raw[0]*1000:.2f}, {raw[1]*1000:+.2f}) mm, "
                             f"보정 후 ({x_mm:.2f}, {y_mm:+.2f}) mm가 "
                             "작업판 X 270~330, Y ±60 mm 밖입니다")
        return pose

    def recheck(self, planned_pose, *, timeout=10.):
        latest = self.snapshot("recheck", timeout=timeout)
        validate_cube_unchanged(planned_pose, latest)
        return latest


def _serve_client(conn, vision, metadata, camera, assets):
    import struct

    _, uid, _ = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    if uid != os.getuid():
        return
    conn.settimeout(2.)
    attached = False
    with conn.makefile("rb") as stream:
        while True:
            if not select.select([conn], [], [], 1.)[0]:
                vision.check()
                continue
            req = _message(stream, 4096)
            op = req.get("op")
            try:
                if not attached:
                    if op != "attach" or req.get("camera") != str(camera):
                        raise ValueError("카메라 대기 프로세스의 설정 경로와 일치하지 않습니다")
                    _check_assets(assets)
                    attached = True
                    data = metadata
                elif op == "check":
                    vision.check()
                    data = None
                elif op == "resume":
                    vision.resume()
                    data = None
                elif op == "pause":
                    vision.pause()
                    data = None
                elif op == "frame" and not vision.paused:
                    wait = req.get("wait")
                    if type(wait) not in (float, int) or not 0 < wait <= 15.:
                        raise ValueError("카메라 응답 대기 범위 오류")
                    data = vision._process.receive(wait)
                elif op == "photo" and vision.paused:
                    vision.control("PHOTO")
                    data = vision._process.receive(5.)
                else:
                    raise ValueError("카메라 대기 상태와 명령이 일치하지 않습니다")
                reply = dict(result=data)
            except (ValueError, RuntimeError, TimeoutError) as exc:
                reply = dict(error=str(exc))
            payload = json.dumps(reply, ensure_ascii=False, allow_nan=False).encode("utf8")+b"\n"
            if len(payload) > _MAX_REPLY:
                raise ValueError("카메라 프레임 응답이 너무 큽니다")
            conn.sendall(payload)
            if "error" in reply:
                return


def standby():
    import fcntl

    runtime = Path(os.environ["POLICY_PYTHON"]).parents[2]
    app = Path(__file__).resolve().parent
    camera = (app.parent / "config/camera.json").resolve(strict=True)
    assets = {path: _file_identity(path) for path in (
        camera, app / "vision/advanced_new.yaml", app / "vision/week07_vision_control/models/advanced_new.pt"
    )}
    vision = _BoardSessionVision(str(runtime / "vision/bin/python"), camera)
    address = _standby_address()
    address.parent.mkdir(mode=0o700, exist_ok=True)
    _require_private(address.parent)
    with (address.parent / "host.lock").open("a") as lock, socket.socket(
            socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("이미 카메라 대기 프로세스가 실행 중입니다") from exc
        if address.exists():
            if not stat.S_ISSOCK(address.lstat().st_mode):
                raise ValueError("카메라 대기 소켓 경로 형식 오류")
            address.unlink()
        listener.bind(str(address))
        try:
            listener.listen(1)
            listener.settimeout(1.)
            metadata = vision.start(standby=False)
            _check_assets(assets)
            vision.pause()
            print(f"YOLO 대기 중 (PID {metadata['pid']})", flush=True)
            while True:
                try:
                    conn, _ = listener.accept()
                except TimeoutError:
                    vision.check()
                    continue
                with conn:
                    try:
                        _serve_client(conn, vision, metadata, camera, assets)
                    except (EOFError, OSError, ValueError):
                        pass
                    finally:
                        vision.pause()
        finally:
            vision.close()
            address.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="JetsonCube YOLO 카메라 대기")
    parser.add_argument("--standby", action="store_true", required=True)
    parser.parse_args()
    try:
        standby()
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"카메라 대기 중단: {exc}\n")
