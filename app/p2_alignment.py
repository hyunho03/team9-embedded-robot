"""Experimental planar alignment derived from the P1 and P2 ruler readings."""

import json
import math

from robot_io import _numbers


CAMERA_SHA256 = "9ab7066633003c72510d81ff763118d86fc2ae9552556e64afb4f6e8dce3e93e"
SOURCE_TRIALS = ("fix7_dakwzhof_0001", "fix7_6jhmfi9u_0001")
PIVOT_MM = (38.8353, -0.00000897657)
ANGLE_DEG = -8.041817376391347
SHIFT_MM = (-13.058792449792207, -1.5779222789349134)
ANGLE_RAD = math.radians(ANGLE_DEG)
COS, SIN = math.cos(ANGLE_RAD), math.sin(ANGLE_RAD)
# Existing 5 mm model floor minimum plus the observed P2 height discrepancy.
FLOOR_THRESHOLD_MM = 23.25


def require_camera(camera_sha256):
    if camera_sha256 != CAMERA_SHA256:
        raise ValueError("P1/P2 alignment requires the camera calibration used for both source trials")


def to_model(board_pose):
    """Take a board pose in metres/radians and return the existing planner's frame."""
    x, y, yaw = _numbers(board_pose, 3, "P1/P2 board cube pose")
    if not (.277 <= x <= .320 and abs(y) <= .008 and abs(yaw) <= math.radians(3)):
        raise ValueError("P1/P2 alignment requires board X 277..320 mm, |Y| <= 8 mm and |yaw| <= 3 deg")
    dx = x * 1000 - PIVOT_MM[0] - SHIFT_MM[0]
    dy = y * 1000 - PIVOT_MM[1] - SHIFT_MM[1]
    model_x = (PIVOT_MM[0] + COS * dx + SIN * dy) / 1000
    model_y = (PIVOT_MM[1] - SIN * dx + COS * dy) / 1000
    model_yaw = math.remainder(yaw - ANGLE_RAD, 2 * math.pi)
    if not (.270 <= model_x <= .330 and abs(model_y) <= .060):
        raise ValueError("P1/P2 aligned pose is outside the checked planner bounds")
    return [model_x, model_y, model_yaw]


def model_to_board_xy(x_mm, y_mm):
    dx, dy = x_mm - PIVOT_MM[0], y_mm - PIVOT_MM[1]
    return [PIVOT_MM[0] + SHIFT_MM[0] + COS * dx - SIN * dy,
            PIVOT_MM[1] + SHIFT_MM[1] + SIN * dx + COS * dy]


def describe(trial_id, board_pose, model_pose):
    return dict(schema="fix7_p1_p2_alignment_v1", trial_id=trial_id, status="planned",
                source_trials=SOURCE_TRIALS, camera_sha256=CAMERA_SHA256,
                raw_board_pose=board_pose, planner_model_pose=model_pose, pose_units=["m", "m", "rad"],
                model_to_board=dict(pivot_mm=PIVOT_MM, angle_deg=ANGLE_DEG, translation_mm=SHIFT_MM),
                vertical_correction_mm=None,
                limits="Two-point planar fit. Board XY predictions are not physical measurements.")


def motion_screen(summary, start, goal):
    """Report experimental limits before asking for physical motion approval."""
    floor, = _numbers([summary["min_jaw_floor_mm"]], 1, "P1/P2 model floor clearance")
    wrist_travel = math.degrees(goal[4] - start[4])
    reasons = []
    if floor < FLOOR_THRESHOLD_MM:
        reasons.append("Model floor clearance below the experimental P1/P2 threshold")
    if abs(wrist_travel) >= 90.:
        reasons.append("P1/P2 aligned plan requires a wrist travel of 90 deg or more")
    return dict(eligible=not reasons, reasons=reasons, model_floor_mm=floor,
                model_floor_threshold_mm=FLOOR_THRESHOLD_MM, wrist_travel_deg=wrist_travel)


def write_sidecar(folder, report):
    staging = folder / "p2_alignment.json.tmp"
    staging.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(folder / "p2_alignment.json")


def add_photo_comparison(folder, report, photo):
    summary = dict(report, status=photo["status"])
    if photo["status"] == "saved":
        source = photo["model_xyz_mm"]["measured"]
        projected = {name: model_to_board_xy(*source[name][:2]) for name in ("fixed", "grasp")}
        cube_mm = photo["cube_reference_mm"]
        summary.update(
            projected_measured_joint_board_xy_mm=projected,
            projected_minus_cube_xy_mm={name: [x - cube for x, cube in zip(point, cube_mm)]
                                         for name, point in projected.items()},
        )
        html = folder / "compare.html"
        existing = html.read_text(encoding="utf-8")
        marker = "<header><h1>정지 자세 비교"
        if marker not in existing:
            raise ValueError("Unrecognized fix7 comparison report")
        banner = ('<p class="caution"><strong>P1/P2 보정 시험.</strong> 아래 모델 좌표와 십자는 '
                  '보정 변환을 적용하기 전의 모델 좌표입니다. 보정 변환을 거친 추정 좌표는 '
                  '같은 폴더의 p2_alignment.json에 있습니다. 집게의 실제 위치는 별도로 측정하세요.</p>\n')
        staging = folder / "compare.html.tmp"
        staging.write_text(existing.replace(marker, banner + marker, 1), encoding="utf-8")
        staging.replace(html)
    write_sidecar(folder, summary)
