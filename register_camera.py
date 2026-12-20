"""Run from JetsonCube_V2 with python3. No ROS or motor commands."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def replace(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        f.write(data)
    temp.replace(path)


def main():
    if not Path("app/vision/check_camera.py").is_file() or not Path("jetson.sh").is_file():
        sys.exit("먼저 JetsonCube_V2 설치 폴더로 이동하세요.")
    sys.path.insert(0, str(Path("app/vision").resolve()))
    import check_camera as check

    config = Path("config")
    camera = config / "camera.json"
    candidate = config / "camera.test.json"
    robot = config / "robot.v1.json"
    receipt = config / "camera.checked.json"
    route = config / "preparation.json"
    old = json.loads(robot.read_bytes())
    bound = old["commissioning"]
    if bound["camera_config_sha256"] != check.sha256(camera):
        sys.exit("기존 camera.json과 robot.v1.json의 카메라 해시가 다릅니다. 변경 없이 중단합니다.")
    if not candidate.is_file():
        sys.exit("config/camera.test.json이 없습니다. 기존 설정은 유지됩니다.")
    new_hash = check.sha256(candidate)
    if new_hash == check.sha256(camera) and receipt.exists():
        try:
            check.validate_receipt(receipt, camera, required_device="0")
        except (ValueError, KeyError, TypeError):
            pass
        else:
            print("이미 등록 완료. Camera registration verified.")
            return
    Path("logs").mkdir(exist_ok=True)
    backup = Path(tempfile.mkdtemp(dir="logs", prefix="camera_backup_"))
    for p in (camera, robot, receipt, route, candidate):
        if p.is_file():
            shutil.copy2(p, backup / p.name)
    print("백업 폴더", backup, flush=True)
    print("시험 보정값 SHA256", new_hash, flush=True)
    # Use V2's official GPU check and its normal receipt invalidation on failure.
    result = subprocess.run(["bash", "jetson.sh", "camera-check", "--calibration", str(candidate)])
    if result.returncode:
        sys.exit("3점 검증 실패. 기존 camera.json과 robot.v1.json을 유지합니다.")
    check.validate_receipt(receipt, candidate, required_device="0")
    if check.sha256(candidate) != new_hash or any(
            p.read_bytes() != (backup / p.name).read_bytes() for p in (camera, robot)):
        sys.exit("검사 중 설정 변경 감지. 등록 중단.")
    if new_hash != bound["camera_config_sha256"]:
        bound["camera_config_sha256"] = new_hash
        try:
            replace(camera, candidate.read_bytes())
            replace(robot, (json.dumps(old, ensure_ascii=False, indent=2) + "\n").encode())
            check.validate_receipt(receipt, camera, required_device="0")
            if json.loads(robot.read_bytes())["commissioning"]["camera_config_sha256"] != check.sha256(camera):
                raise ValueError("카메라 해시 불일치")
            if route.exists():
                if not (backup / route.name).exists() or route.read_bytes() != (backup / route.name).read_bytes():
                    raise ValueError("검사 중 준비 경로 변경 감지")
                route.replace(backup / route.name)
                print("이전 준비 경로를 백업했습니다. 가이드 6번에서 다시 등록하세요.")
        except BaseException:
            for p in (camera, robot):
                replace(p, (backup / p.name).read_bytes())
            raise
    print("Camera registration verified.")
    print("정식 카메라 설정, 로봇 설정, GPU 3점 검사 결과 일치")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError) as exc:
        sys.exit(f"등록 확인 실패: {exc}")
