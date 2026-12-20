"""Camera-only measurement at grid E. Does not publish poses or update calibration."""
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import check_camera
import live_pose

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "app"))
import p2_alignment


def summarize(frames):
    counts = Counter()
    last = None
    inside = 0
    for row in frames:
        last = row
        counts[row["reason"]] += 1
        if row["valid"]:
            inside += int(live_pose.inside_spawn(1000*row["x_m"], 1000*row["y_m"]))
    report = dict(camera_only=True, target_mm_deg=[270, 0, 0], frames=dict(counts),
                  stable_in_spawn=inside, observed_mm_deg=None)
    if not last or not last["valid"] or last.get("inference_device") != "cuda:0":
        return report
    raw = [last[k] for k in ("x_m", "y_m", "yaw_rad")]
    observed = [1000*raw[0], 1000*raw[1], math.degrees(raw[2])]
    if not all(map(math.isfinite, observed)):
        raise ValueError("유효하지 않은 좌표")
    report.update(observed_mm_deg=observed, in_spawn=live_pose.inside_spawn(*observed[:2]),
                  error_mm_deg=[observed[0]-270, *observed[1:]])
    try:
        p2_alignment.to_model(raw)
    except ValueError as exc:
        report["p2_input_rejection"] = str(exc)
    return report


def main():
    camera = ROOT / "config/camera.json"
    receipt = check_camera.validate_receipt(camera.with_name("camera.checked.json"), camera, required_device="0")
    p2_alignment.require_camera(receipt["camera_sha256"])
    # E is on the 270 mm boundary. Measure both sides for diagnostics only.
    estimator = live_pose.StablePose(*live_pose.load_calibration(camera), require_spawn=False)
    if estimator.status != "registered":
        raise ValueError("카메라 등록 확인 필요")
    args = SimpleNamespace(source=None, sensor_id=None, device="0", max_frames=45,
                           retry_scanlines=False, include_frame=False, evidence_frames=False)
    with closing(live_pose.pose_frames(args, estimator)) as frames:
        report = summarize(frames)
    now = datetime.now(timezone.utc)
    report.update(utc=now.isoformat(), camera_sha256=receipt["camera_sha256"])
    folder = ROOT / "logs/p1_diagnostics"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / now.strftime("board_E_%Y%m%dT%H%M%S_%fZ.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("카메라 전용 검사 | 실물 구동 없음", path)
    print("프레임 집계", report["frames"], "기존 카메라 영역 내 안정 관측", report["stable_in_spawn"])
    if report["observed_mm_deg"] is None:
        raise SystemExit("마지막 프레임에서 안정적인 GPU 관측을 얻지 못했습니다.")
    print("큐브 중심 X %.2f mm, Y %+.2f mm, yaw %+.2f°" % tuple(report["observed_mm_deg"]))
    if not report["in_spawn"]:
        print("기존 카메라 작업 영역 밖")
    if "p2_input_rejection" in report:
        print("기존 P2 보정 입력 차단", report["p2_input_rejection"])


if __name__ == "__main__":
    main()
