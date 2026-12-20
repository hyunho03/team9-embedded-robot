# JetsonCube fix7 | P1·P2 보정 인수인계

## 2026-12-19 23시 18분 이후 · E점과 새 관절 기록

- 이전 회차보다 최근 진단이 `logs/p1_diagnostics/`에 있다. 사용자의 희망 위치는 격자 E (270, 0) mm, yaw 0°다. `board_E_20261219T141525_346777Z.json`에서 안정 관측 30개 중 기존 영역 내 0개, 최종 X 268.682 mm, Y +7.069 mm, yaw +0.203°였다. X가 카메라 하한 270 mm와 보정 하한 277 mm보다 작다. 목표값 270 mm 자체도 기존 보정 범위 밖이다.
- 사용자 승인 후 사용자가 `p1_driver_feedback.sh`로 드라이버를 시작했다. `feedback_LAMSogWx/feedback.json`에 피드백 101건의 주기 통계와 마지막 관절값이 있다. 드라이버 재시작 금지. 다음 접속 시 실행 상태와 현장 지지를 다시 확인한다. 시작 로그로 현재 토크 상태를 확정할 수 없다.
- `feedback_LAMSogWx/board_E_offline.json`은 서로 다른 시각의 카메라와 피드백으로 모델을 외삽한 무구동 분석이다. 마지막 관절값에서 정적 20.788 mm, 출발 구간 최저 15.563 mm로 23.25 mm 미달이다. 가상 wrist_flex −0.15 rad 변경 시 최저 28.966 mm다. 해당 자세로 이동하는 경로를 검증한 것은 아니다. 실물 이동 없음.
- 동일 자세와 배치로 재시험하지 않는다. 장비 절차상 가능한 다른 출발 자세 확인 및 E점 보정 적용 범위 문제를 별도로 해결해야 한다. 실물 접근 전에는 새 관측과 출발 관절각으로 정식 direct-check가 필요하다.

## 2026-12-19 추가 진단 · 다음 작업 우선순위

- 최신 사용 회차가 여전히 `fix7_nzrksut5_0001`이면 같은 출발 자세로 큐브 방향만 바꾼 재검사는 생략한다. 새 로그가 있으면 먼저 읽는다. P1/P2 실측과 기존 보정을 유지한다.
- 실제 관측 X 277.460 mm, Y +6.503 mm, yaw −3.603°로 입력이 거절됐다. 이 회차의 field_dc0jtyib/events.jsonl에는 같은 자세의 피드백 50건과 목표 0건이 있다. 과거 기록이며 현재 자세나 토크 상태를 나타내지 않는다.
- Jetson에서 기존 계획기로 XY를 유지하고 yaw 0°를 **가정**했다. 기록 자세에서 정적 모델 여유 20.956 mm, 출발 구간 최저 15.725 mm로 기준 23.25 mm 미달이다. 가상 출발 자세에서만 wrist_flex를 기록 대비 −0.15 rad 바꾸면 정적 35.878 mm, 최저 29.348 mm, 손목 회전량 −0.641°, 상공 경로 검사 통과다. 이는 그 자세까지의 이동 계획이나 실물 조작 지시가 아니다.
- 다음은 현장 드라이버·세션 및 지지 상태와 실제 출발 자세 확인이다. 기존 자세라면 기준을 충족할 출발 자세 준비가 별도로 필요하다. 사용자 명시적 승인 전 로봇팔 이동, 토크 변경, 드라이버 조작 금지. 안전하게 준비된 상태에서 큐브 면 정렬 후 아래의 실시간 direct-check를 한 번 수행한다. 이 작업 환경에서는 호스트 프로세스와 카메라·GPU 장치가 격리되어 실시간 검사를 하지 못했다.
- 별도 진단은 `.runtime/policy/bin/python -B app/p1_diagnose.py`로 최신 무구동 로그를 읽는다. 가상 비교 결과는 `logs/p1_diagnostics/fix7_nzrksut5_0001.txt`에 보관했다. 필요할 때만 `OPENBLAS_NUM_THREADS=1 .runtime/policy/bin/python -B app/p1_diagnose.py --compare logs/fix7_nzrksut5/trial_0001`로 재현한다. 이 도구는 ROS와 카메라를 열지 않는다. 실물 경로 승인은 별도다.
- 설치 코드와 허용 범위는 유지했다. Sync1 재시도 시간을 반영해 사진 모의 시험을 수정했고 진단 시험을 추가했다. 기존 파일 백업은 `logs/.p1_diagnostics_backup/`에 있다.

아래는 최초 인수인계 내용이다.

## 1. 여기서 이어서 작업

**현재 목표는 설치된 보정으로 P1 무구동 경로를 한 번 완성하는 것이다.** 기존 P1·P2 실측은 이미 보정에 사용했다. 보정 후 실물 접근과 오차 측정은 아직 하지 않았다.

- 장비는 `tue@soda-desktop`, 마지막 접속 주소는 `192.168.5.6`, 작업 폴더는 `~/JetsonCubeFix7/JetsonCube_V2`다. 사용자는 한국어로 간결한 결과와 복사 가능한 명령을 원한다.
- 마지막으로 전달받은 회차는 `fix7_nzrksut5_0001`이다. 큐브 검출 성공. X 277.46 mm와 Y +6.50 mm는 통과했다. **yaw −3.60°의 절댓값이 3° 한도를 0.60° 초과**해 보정 입력 단계에서 중단됐다. 이 회차에서 계획과 모터 출력은 없었다.
- 사용자에게 **중심을 유지한 채 큐브 면을 격자와 평행하게 맞추도록** 안내한 상태다. 실제 조정 및 재시험 여부는 미확인이다. 먼저 더 최근 로그가 있는지 읽는다. 이미 통과했다면 같은 시험을 반복하지 않는다.
- 현장 드라이버·세션·토크 상태는 미확인이다. CLI의 첫 작업은 아래 읽기 전용 확인이다. 로봇 이동, 토크 변경, 드라이버 시작·종료, 전원 조작은 자동 실행하지 않는다. 이 문서는 실물 구동 승인이 아니다.

### 첫 작업 · 기존 파일과 최근 로그 읽기

아래는 셸에서 실행한다. `START` 입력 대기 화면이라면 별도 SSH 셸에서 읽는다. 카메라나 드라이버를 열지 않는다.

```bash
cd "$HOME/JetsonCubeFix7/JetsonCube_V2" || exit 1
/usr/bin/python3 -I -B "$HOME/fix7_p2.pyz" status
pgrep -af '[a]rm_driver.arm_io|[d]irect_session.py|[l]ive_pose.py' || true
sha256sum config/camera.json app/p2_alignment.py app/direct_session.py
python3 -B - <<'PY'
import json, math
from pathlib import Path
attempts = sorted(Path("logs").glob("fix7_*/trial_*/attempt.json"),
                  key=lambda p: p.stat().st_mtime_ns, reverse=True)
shown = 0
for path in attempts:
    a = json.loads(path.read_text())
    if a.get("status") in ("unused", "waiting"):
        continue
    print(path.parent, a.get("stage"), a.get("status"), a.get("reason", ""))
    log = path.parent / "motion/direct.jsonl"
    if log.exists():
        with log.open() as stream:
            for line in stream:
                r = json.loads(line)
                event = r.get("event")
                if event == "camera_snapshot":
                    print("  X %.2f mm  Y %+.2f mm  yaw %+.2f deg" %
                          (1000*r["x_m"], 1000*r["y_m"], math.degrees(r["yaw_rad"])))
                elif event in ("camera_wait", "aborted"):
                    print(" ", event, r.get("reason"))
                elif event == "p2_alignment_screen":
                    print("  eligible", r.get("eligible"), "floor_mm", r.get("model_floor_mm"),
                          "wrist_deg", r.get("wrist_travel_deg"), r.get("reasons"))
    shown += 1
    if shown == 5:
        break
PY
```

위 출력은 과거 회차다. 프로세스 유무만으로 실제 토크 상태를 판단할 수 없다. 사용자가 이미 제공한 로그를 다시 붙여 넣도록 요청하지 말고 Jetson 파일에서 직접 읽는다.

### 다음 분기

1. **최근 기록이 여전히 yaw 초과라면** 사용자가 안전하게 작업판에 접근할 수 있을 때 큐브 중심은 유지하고 면만 격자와 평행하게 맞춘다. 목표는 X 약 280 mm, Y 약 0 mm, yaw 약 0°다. 빨간 점 중앙을 P1이라고 단정하지 않는다. 등록 격자 중앙 E의 기준 X는 270 mm다.
2. **기존 드라이버가 정상 동작하고 다른 카메라 세션이 없으면** 아래 무구동 검사를 진행한다. 기존 드라이버를 중복 실행하지 않는다. 출발 자세가 달라졌거나 드라이버가 없다면 사용자가 장비 절차로 준비해야 한다. 이 세션은 대화형 TTY를 요구한다. `echo START | ...`로 입력을 주입하지 않는다.
3. 이미 `direct-check`가 `completed`라면 아래 판정 기준을 적용한다. 최초 목표는 보정된 계획과 차단 사유를 확인하는 데까지다.

```bash
cd "$HOME/JetsonCubeFix7/JetsonCube_V2" &&
bash jetson.sh session direct-check --mode dev --fix7 --p2-align
```

준비 안내가 뜨면 `START`를 한 번 입력한다. 결과 출력 후 다음 START 안내에서 `QUIT`한다. 세션이 이미 같은 옵션으로 START를 기다리면 새 프로세스를 띄우지 않는다.

- `raw_board_pose`는 원래 관측값, `planner_model_pose`와 `pose`는 보정된 모델 입력이다. 단위는 m, m, rad다. 보정된 입력 좌표로 큐브를 다시 옮기지 않는다.
- `completed`는 계산 완료다. `p2_alignment_motion_screen.eligible`, `reasons`, `model_floor_mm`, `wrist_travel_deg`를 함께 보고한다. `eligible=false`면 보정 실물 접근이 차단된다. `true`여도 실물 안전이나 정렬 정확도가 확인된 것은 아니다.
- 결과는 `logs/<세션>/trial_0001/attempt.json`과 `motion/direct.jsonl`, `motion/p2_alignment.json`에 남는다. 세션 내 두 번째 시도는 `trial_0002`다. 보정 입력에서 거절되면 `p2_alignment.json`이 없을 수 있다. 이때는 `direct.jsonl`의 `camera_snapshot`을 읽는다.

## 2. 설치 상태와 변경 범위

Jetson 사용자가 `apply`와 `status`에서 모두 **FIX7_P2_ALIGNMENT**를 확인했다. Sync1 위에 설치한 선택형 패치다. 정상이라면 재설치할 필요가 없다.

| 경로 | 역할 |
|---|---|
| `~/fix7_p2.pyz` | 설치 도구. `status`와 `report`는 조회용 |
| `~/JetsonCubeFix7_backups/fix7_sync1_before_p2.zip` | 설치 전 원본 백업 |
| `app/direct_session.py` | 세션 제어, 입력 변환, 경로 판정, 승인 후 큐브 재확인 |
| `app/p2_alignment.py` | 평면 좌표 변환, 카메라 해시와 범위 검사, 보정 결과 저장 |
| `app/session_vision.py`, `app/vision/live_pose.py` | 안정 관측 요청과 기존 작업 영역 판정 |
| `app/vision/week07_vision_control/models/advanced_new.pt` | 기존 YOLO 모델 |
| `~/p1_check.py` | 사용자가 Jetson에서 실행한 독립 카메라 진단 도구 |

패치는 `app/direct_session.py`를 교체하고 `app/p2_alignment.py`를 추가했다. YOLO 가중치, 카메라 보정, `motion_001` 정책, 서보 영점, 드라이버와 Z값은 유지했다. `--p2-align`은 `--mode dev --fix7`에서만 활성화된다. 옵션을 빼면 기존 방식이다.

배포 당시 SHA-256 기준값은 아래와 같다. 일치 여부와 별개로 베이스·카메라·작업판을 옮겼다면 두 점 보정의 전제를 다시 확인한다.

```text
9ab7066633003c72510d81ff763118d86fc2ae9552556e64afb4f6e8dce3e93e  config/camera.json
6b1773e29d294fd7e08973f03f41df7dbdc7ed64d2f5bb7b001ec615b2b3109f  app/p2_alignment.py
bf665be7e40aede48de8fbcfc0d5acdc56a69d79d71438c2e4ce5ae2cd43b0be  app/direct_session.py
0098c5ee9afa3c0dbf52f562e42f1b533977d0c36feb67ea073356ccfaf8c53e  ~/fix7_p2.pyz
```

설치 도구는 알려지지 않은 파일 변경을 거부한다. 직접 코드를 수정하기 전 원본과 해시를 별도 보존한다. 원복이 필요하면 변경 사항을 먼저 분리하고 현장에서 안전 종료를 완료한 후에만 `/usr/bin/python3 -I -B "$HOME/fix7_p2.pyz" restore`를 사용한다. 원복 예상 버전은 `FIX7_SYNC1`이다.

## 3. P1·P2 보정 전 실측

로봇 뒤에서 작업판을 볼 때 앞쪽이 +X, 왼쪽이 +Y다. 큐브 한 변은 25 mm다. XY 실측은 큐브 중심에서 **오른쪽 고정 집게 안쪽 패드 중심**까지라고 해석했다. 높이는 작업판 윗면부터 집게 최하단까지다. 사용자 실측의 기준점이 두 집게 사이 중점이나 외곽이었다면 모델과의 대응이 달라진다.

| 항목 (mm) | P1 | P2 |
|---|---:|---:|
| 보정 전 실물 회차 | `fix7_dakwzhof_0001` | `fix7_6jhmfi9u_0001` |
| 이동 전 큐브 XY | 277.975, +3.909 | 318.835, +3.832 |
| 자로 잰 상대 위치 | 오른쪽 45, 뒤 20 | 오른쪽 50, 뒤 20 |
| 고정 패드 실측 XY − 큐브 | −20, −45 | −20, −50 |
| 관절각 기반 고정 패드 XY | 274.858, −6.632 | 314.866, −5.961 |
| 모델 고정 패드 XY − 큐브 | −3.117, −10.540 | −3.969, −9.794 |
| 실측 − 모델 XY | −16.883, −34.460 | −16.031, −40.206 |
| 집게 최하단 실측 높이 | 50 | 45 |
| 모델 최하단 높이 | 65.59 | 63.25 |
| 실측 − 모델 높이 | −15.59 | −18.25 |
| 정착 사진 판정 | saved / yaw_uncertain | saved / ok |
| 같은 큐브 좌표를 보정한 계획 입력 XY | 287.79, +40.71 | 328.25, +46.35 |

원본은 `logs/fix7_dakwzhof/trial_0001/motion/fix7.json`과 `logs/fix7_6jhmfi9u/trial_0001/motion/fix7.json`이다. 둘 다 `cube_reference_source=pre_motion_fixed_cube`다. P2 전후 사진 간격 약 200.4초에는 승인 대기가 포함된다.

`model_xyz_mm.measured.fixed`는 정착 관절각으로 계산한 위치다. 고정 패드와 `grasp`는 약 12.5 mm 떨어져 있다. `midpoint`도 다른 점이다. 높이는 MuJoCo 고정 집게 메시의 최저 Z에서 작업판 윗면 Z를 뺀 값으로 계산했다. 패드 좌표의 Z나 큐브 윗면까지의 높이 차를 하강 거리로 쓰지 않는다.

## 4. 적용된 보정과 검증 한계

노트북의 `base_alignment.fit_points`로 두 대응점에 회전과 평행이동을 맞췄다. 실행에 필요한 상수는 Jetson의 `app/p2_alignment.py`에 있다.

- 모델에서 작업판으로 변환할 때 어깨 회전축 P = (38.8353, −0.00000897657) mm를 중심으로 θ = −8.041817° 회전하고 t = (−13.058792, −1.577922) mm를 더한다.
- 계획 입력은 역변환 `model = P + R(−θ) · (board − P − t)`를 적용한다. 방향은 `yaw_model = yaw_board − θ`를 라디안으로 계산한다. 기존 정책, 역기구학, 경로 검사 전에 한 번만 변환한다. 서보 영점에 이 각도를 더하지 않는다.
- 같은 두 점에서 계산한 거리 오차 RMS는 회전만 12.61 mm, 평행이동만 2.90 mm, 두 변환을 함께 적용하면 0.58 mm다. **0.58 mm는 피팅 잔차다. 실물 정확도는 미검증이다.** 두 점이 약 41 mm 간격으로 거의 일직선이어서 다른 Y 위치로 일반화하기 어렵다.
- 기존 카메라 영역은 X 270~330 mm, Y ±60 mm다. 보정 전 원시 관측은 X 277~320 mm, Y ±8 mm, yaw ±3°로 추가 제한한다. 변환 후 계획 입력은 X 270~330 mm, Y ±60 mm 안에 있어야 한다. 경계값으로 강제 치환하지 않는다.
- 보정 모드에서는 모델상 최저 바닥 여유가 **23.25 mm 미만**이거나 손목 회전량의 절댓값이 **90° 이상**이면 이동을 차단한다. 23.25 mm는 관측한 높이 차 18.25 mm에 기존 기준 5 mm를 더한 시험용 보수 기준이다. 실제 오차 상한을 보증하지 않는다.
- 원래 출발각을 사용한 가상 시험에서 P1 17.89 mm, P2 16.58 mm로 모두 차단됐다. 이는 현재 Jetson의 새 출발 자세 측정값과 구분한다. 여유가 큰 가상 자세 두 건은 접근과 촬영까지 통과했다. 노트북 Ubuntu 임시 설치본에서 Sync1 및 검산 테스트 202건, 보정 테스트 20건을 통과했다. 실제 보정 후 위치 오차는 별도 실측해야 한다.

## 5. 실패 이력과 원인 분리

| 순서 | 증거 | 해석 |
|---|---|---|
| 1 | `fix7_qx68cy1f_0001`, `fix7_5bi4uska_0001` | 두 회차 모두 `camera_wait: outside_spawn_range` 이후 약 20초에 `No response from vision/live_pose.py`로 중단 |
| 2 | `~/p1_check.py` 60프레임 | 안정 대기 15, 범위 밖 45. X 268.71, Y +11.04 mm. 기존 X 하한에서 1.29 mm 부족 |
| 3 | `fix7_nzrksut5_0001` | 배치 변경 후 X 277.46, Y +6.50 mm로 기존 검출 통과. 보정 입력에서 yaw −3.60°만 초과 |

첫 두 회차는 보정 함수에 도달하기 전이었다. 세션은 같은 대기 이유를 반복 기록하지 않는다. 마지막 타임아웃 문구 하나만으로 카메라 중단이나 메모리 부족을 단정하지 않는다. 최근 회차와 과거 회차의 원인이 다르다.

카메라만 다시 볼 필요가 있을 때만 기존 카메라 세션을 종료한 뒤 아래를 실행한다. 60프레임을 읽어 원시 XY와 목표까지의 차이를 표시한다. 항상 반복할 필요는 없다.

```bash
cd "$HOME/JetsonCubeFix7/JetsonCube_V2" &&
.runtime/vision/bin/python -I -B "$HOME/p1_check.py"
```

계속 yaw가 흔들리면 `bash jetson.sh camera-debug --max-frames 45`의 `frames.jsonl`과 오버레이에서 가림, 큐브 선택, 방향 분산을 확인한다. 드라이버 종료나 허용 범위 확대부터 시도하지 않는다. 코드 개선 후보는 범위 초과 시 실제 X·Y·yaw 및 초과 항목을 출력하고, 시간 초과 시 마지막 대기 사유를 보존하는 것이다. 아직 설치된 패치에는 이 개선이 없다.

## 6. 실물 접근으로 넘어갈 때 유의할 점

- 사용자 현장 확인과 명시적 승인 전에는 `direct-hover`, `MOVE`, 드라이버 재시작, 토크 변경을 수행하지 않는다. 터미널의 `QUIT`은 세션 종료이며 자동 복귀 기능이 없다.
- 과거 P2 종료 후 사용자가 팔이 계속 고정됐다고 보고했다. 드라이버 재시작 후 해소됐다고 했지만 원인은 확정되지 않았다. 드라이버 시작·종료 양쪽에서 전체 서보 토크 해제를 시도한다. 종료 메시지로 개별 서보 해제를 확정할 수 없다. 공중에서 임의로 드라이버를 끄거나 켜지 않는다. 장비 지정 기계적 지지·정지·복귀 절차를 따른다.
- 현재 접근은 고정 큐브의 새 15프레임 안정 관측을 사용한다. 보정 실물 모드는 사용자의 MOVE 승인 뒤, 모터 출력 전에 5초 안에 큐브를 재확인하고 원래 관측과 2.5 mm 또는 3°를 초과해 다르면 중단한다. 이동 중 영상으로 팔과 큐브를 연속 추적하는 기능은 없다. 목표는 열린 집게로 상공에 접근하는 단계까지다.
- 보정 후에는 같은 회차의 `motion/fix7.json`, `motion/p2_alignment.json`, `motion/direct.jsonl`, 전후 사진을 함께 본다. `fix7.json`과 `compare.html`의 모델 좌표는 변환 전 값이다. `p2_alignment.json`의 `projected_minus_cube_xy_mm.fixed`는 보정 후 추정값이다. 같은 패드 기준 실측과 비교해 잔여 XY 및 최하단 높이를 기록한다. P1에서 개선 여부를 확인하기 전에는 하강·닫기·들기 단계로 확장하지 않는다.
