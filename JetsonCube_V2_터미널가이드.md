# JetsonCube V2 터미널별 실행 순서

**첫 목표는 빈 작업판에서 준비 이동을 기록하고, 다음 회차에 큐브를 향해 반속으로 접근하는 것입니다.** 준비와 접근은 각각 출발 자세에서 시작합니다. 한 회차가 끝날 때마다 팔을 지지한 뒤 장비의 정해진 절차로 같은 출발 자세를 복원합니다. 목표 자세 유지 중인 팔을 손으로 밀지 않습니다.

| 터미널 | 역할 |
|---|---|
| Windows PowerShell | ZIP 전송, 회차 폴더 회수 |
| Jetson A | 설치·점검 후 드라이버를 계속 실행 |
| Jetson B | 카메라·관절 확인, 출발 자세 등록과 시험. 기록기는 자동 실행 |

명령은 한 단계씩 실행합니다. 오류가 뜨면 다음 단계로 넘어가지 않습니다. 실제 움직임은 **7번부터** 시작합니다. 드라이버 시작과 종료 시에는 토크가 풀릴 수 있으므로 팔을 받쳐 둡니다. 현장 정지 수단을 확보하고 작업 영역을 비웁니다. 프로그램의 Ctrl+C나 ROS 확인 응답만으로 물리적 정지를 보장할 수 없습니다.

## 1. Windows에서 Jetson으로 전송

- [ ] USB로 옮길 때는 ZIP을 Jetson 홈에 둡니다. 네트워크 전송은 아래 PowerShell을 사용합니다.

```powershell
Set-Location -LiteralPath 'C:\Users\hyunh\Desktop\3-2\임베실\TermProject_final'
$jetson = Read-Host 'Jetson 계정@주소'
scp .\JetsonCube_V2.zip "${jetson}:~/"
```

## 2. Jetson A에서 새 폴더에 설치

- [ ] 새 Bash 터미널에서 실행합니다. V1과 수업 폴더는 그대로 둡니다. 이전 실습 환경을 source하지 않습니다. ARM64, Ubuntu 22.04, 시스템 Python 3.10 및 압축 해제·설치·로그용 여유 공간을 확인합니다.

```bash
uname -m
cat /etc/os-release
/usr/bin/python3 --version
df -h "$HOME"
install_dir=$(mktemp -d "$HOME/JetsonCubeV2.XXXXXXXX") &&
  unzip -q "$HOME/JetsonCube_V2.zip" -d "$install_dir" &&
  cd "$install_dir/JetsonCube_V2" &&
  pwd
```

- [ ] 마지막 줄에 출력된 **실제 경로**를 기록합니다. 예를 들어 `/home/jetson/JetsonCubeV2.a1b2c3d4/JetsonCube_V2`입니다. B에서 이 값을 붙여 넣습니다. `pwd`는 현재 위치를 출력하는 명령입니다.
- [ ] 아래 검사는 모터를 구동하지 않습니다. `inspect-gpu`는 설치 전 상태이므로 torchvision이 없을 수도 있습니다.

```bash
sha256sum --quiet -c SHA256SUMS
bash jetson.sh inspect-gpu
bash jetson.sh setup policy
bash jetson.sh setup driver
bash jetson.sh setup vision
bash jetson.sh verify
```

- [ ] `verify`에서 정책 214개가 PASS, CUDA 연산·NMS·YOLO 검증 성공, 저장 이미지 2장 검사와 ROS 확인 성공을 확인합니다. 설치 직후 `cat .runtime/vision/device` 값은 `0`입니다. **성공하면 3번을 건너뜁니다.**

## 3. Jetson A에서 GPU 설치 실패 시에만

- [ ] `logs/gpu/`의 최신 로그를 봅니다. 기존 Jetson의 NVIDIA Torch 및 CUDA torchvision이 호환되면 기본 설치로 충분합니다. 기본 Torch가 CPU 전용이거나 CUDA NMS가 없을 때는 아래 오프라인 빌드를 사용합니다.

```bash
bash jetson.sh build-gpu
bash jetson.sh setup vision
bash jetson.sh verify
```

빌드 시 시스템의 NVIDIA Torch 2.4 계열을 우선 사용합니다. 해당 환경이 없으면 L4T R36.3 및 CUDA 12.2 조건에서만 동봉된 NVIDIA Torch 휠을 사용합니다. torchvision 0.19.0은 Jetson에서 한 번 컴파일합니다. CUDA 개발 도구(nvcc), g++, Python 3.10 개발 헤더와 JetPack 라이브러리가 필요하며 시간이 걸립니다. 실패하면 `logs/gpu/build.*.log`와 `inspect-gpu` 결과를 보존하세요. 이전에 만들었던 다른 버전의 가상환경을 통째로 덮어쓰지 않습니다.

- [ ] 빌드 도구가 없지만 **같은 Jetson에 팀원이 검증한 GPU용 가상환경**이 있을 때 쓸 수 있는 대체 설치입니다. 처음 한 번만 해당 Python 경로를 읽어 패키지를 V2 안에 복사합니다. 외부 환경을 활성화하지 않습니다. 직접 빌드한 휠이 있으면 그 휠이 우선하므로 이 대체 방법은 새 설치에서 사용합니다.

```bash
read -r -p '정상 GPU 환경의 bin/python 절대 경로 > ' donor
bash jetson.sh setup vision --import-from "$donor"
bash jetson.sh verify
```

- [ ] GPU 검증이 실패하면 실물 시험을 중단하고 로그를 확인합니다. CPU 강제 지정으로 통과시킬 수 없습니다.

## 4. Jetson A에서 드라이버 실행

- [ ] 다른 드라이버를 사용 중이라면 먼저 팔을 지지하고 해당 드라이버를 종료합니다. 기본 포트가 실제 장비와 일치하는지 확인합니다. 아래 드라이버는 켜 둡니다.

```bash
pwd
ls -l /dev/ttyACM0
bash jetson.sh driver
```

- [ ] 시작 로그에서 설정 경로, 30 Hz 제어·20 Hz 발행, 토크 해제 상태를 확인합니다. `logs/driver/`에 드라이버 기록이 저장됩니다. 6주차 후보는 100 Hz와 50 Hz입니다.

## 5. Jetson B에서 관절과 카메라 확인

- [ ] 새 터미널을 열고 첫 줄을 입력한 뒤 A의 `pwd` 출력값을 붙여 넣습니다. 아래 명령을 한 줄씩 실행합니다.

```bash
read -r -p 'A에서 확인한 설치 폴더 절대 경로 > ' cube_dir
cd "$cube_dir" && pwd
bash jetson.sh profile status
bash jetson.sh profile feedback --seconds 5
```

- [ ] 실행 중인 드라이버의 설정 해시·경로가 일치하고 여섯 축 관절값과 실제 수신 간격이 표시돼야 합니다. 피드백이 끊기거나 다른 설치본을 가리키면 A부터 다시 확인합니다.
- [ ] 큐브 하나를 베이스 기준 X 300 mm, Y 0 mm 부근에 놓고 정지시킵니다. 다른 카메라 프로그램을 종료합니다.

```bash
bash jetson.sh camera-benchmark
```

- [ ] `status`가 `passed`이고 `valid_fresh_poses`가 1개 이상인지 확인합니다. 15프레임 연속 검출, 프레임 간격과 좌표 나이 0.5초 이내 조건을 적용합니다. 실패하면 아래 진단만 실행하고 `logs/camera_debug_*`의 이미지와 ZIP, 벤치마크 폴더를 보관합니다.

```bash
bash jetson.sh camera-debug --max-frames 30
```

- [ ] 벤치마크 통과 후 아래 명령을 실행하고 세 위치를 순차 확인합니다. 각 위치에 큐브 **중심**과 변의 방향을 맞춘 뒤 손을 떼고 Enter를 누릅니다.

```bash
bash jetson.sh camera-check
```

| 번호 | X (mm) | Y (mm) | yaw |
|---|---:|---:|---:|
| 1 | 270 | 0 | 0° |
| 2 | 300 | −45 | +26.565° |
| 3 | 300 | +45 | −26.565° |

- [ ] 3점 모두 위치 오차 8 mm 이내, 방향 오차 8° 이내일 때 `config/camera.checked.json`이 등록됩니다. 실패하면 이전 결과가 회차 안에 보관되고 통과 인증이 해제됩니다. 재시도는 `bash jetson.sh camera-check`를 그대로 사용합니다. 기존 파일을 삭제할 필요가 없습니다. 각 점의 30초 대기는 과제 타이머와 별개입니다.

## 6. Jetson B에서 출발 자세와 준비 경로 등록

- [ ] 작업판을 비웁니다. 팔을 지지한 상태에서 평소의 재현 가능한 출발 자세를 유지하고 5초간 정지 기록을 얻습니다. 마지막에 나온 `field_....zip` 경로를 복사합니다.

```bash
bash jetson.sh capture-start
```

- [ ] 아래 첫 줄에 출발 ZIP **절대 경로**를 입력합니다. 경유 자세가 필요하면 각 자세도 별도 `capture-start`로 기록한 뒤 마지막 명령에 출발 ZIP 다음부터 순서대로 경유 ZIP 경로를 추가합니다.

```bash
read -r -p '출발 Field ZIP 절대 경로 > ' start_zip
bash jetson.sh make-route "$start_zip"
```

- [ ] 시뮬레이션 경로 검사와 예상 준비 소요시간을 확인합니다. 실제 작업판, 큐브 위치, 손끝과 팔 전체의 여유를 확인할 수 있을 때만 근거를 입력합니다. 직접 경로가 불가능하면 경유 자세를 추가해 재검사합니다. `shoulder_lift`가 −1.74533 rad 미만이면 관절 제한을 바꾸지 말고 범위 안의 출발 자세를 새로 기록합니다.
- [ ] 준비 자세는 `[0, -1, 1.25, 0.35, 0, 0.43]` rad입니다. 경유 자세를 기록했다면 출발 자세로 복귀한 뒤 아래 무구동 검사를 합니다. 기존 출발 자세와 각 축의 편차는 기본 0.02 rad 이내여야 합니다.

```bash
bash jetson.sh prepare --dry-run
```

- [ ] 기존 경로를 새로 등록할 때만 아래처럼 기존 파일을 보관한 후 6번을 반복합니다.

```bash
backup=$(mktemp -d "$PWD/logs/old-route.XXXXXXXX") &&
  mv -- config/preparation.json "$backup/"
```

## 7. Jetson B에서 첫 실물 이동과 반속 접근

**한 번에 한 회차만 실행합니다.** 시험 전에 팔의 이동 영역을 비우고 정지 수단을 확인합니다. 각 명령은 기록기와 사전 확인을 거쳐 시작 신호를 기다립니다. 화면에 시작 안내가 나오면 주변을 확인한 뒤 Enter를 누릅니다.

- [ ] **첫 실제 이동**은 큐브를 치운 상태에서 준비 자세까지만 진행합니다. 모터가 움직일 수 있습니다.

```bash
bash jetson.sh trial prepare
```

- [ ] 준비 자세 도달과 실제 관절 움직임을 관찰합니다. 움직임이 없거나 예상 밖의 움직임·접촉이 생기면 즉시 시험을 중단합니다. 종료 후 `logs/trial_prepare_*`의 `attempt.json`과 `motion/`을 확인합니다. `ready_pose_reached`는 준비 동작 종료를 뜻합니다.
- [ ] **다음 회차 전** 팔을 지지하고 A에서 드라이버를 종료한 뒤 장비 절차에 따라 출발 자세를 복원합니다. A에서 다시 `bash jetson.sh driver`를 실행하고, B에서 `profile feedback`과 `prepare --dry-run`을 다시 확인합니다. 팔이 토크로 버티는 동안 손으로 자세를 바꾸지 않습니다.
- [ ] 큐브 중심을 X 300 mm, Y 0 mm 부근에 놓고 손을 뗍니다. 첫 명령은 모터를 움직이지 않고 좌표와 정책 출력을 확인합니다.

```bash
bash jetson.sh preview
```

- [ ] 위치·방향이 실제 배치와 일치할 때 아래 **반속 접근**을 한 번 실행합니다. 출발 자세에서 준비 이동 후 큐브 위치를 새로 읽고, 접근 가능성을 검사한 다음 그리퍼를 닫기 전에 멈춥니다.

```bash
bash jetson.sh trial approach
```

- [ ] 화면에서 회차 경로를 기록합니다. 현장 관찰은 성공 `s`, 실패 `f`, 미판정 Enter입니다. 허공을 잡았으면 `f`로 기록하고 실패 구간과 실제 그리퍼 중심에서 큐브 중심을 뺀 X·Y 편차(mm)를 입력합니다. 모르면 Enter를 누르고 메모에 영상 이름을 남깁니다.
- [ ] **기준 반속 접근이 첫 목표입니다.** 관절 응답이 불안정하거나 예상과 다르면 8번으로 넘어가기 전에 로그를 분석합니다. 기준 설정에서 정속을 바로 시도하지 않습니다.

## 8. 별도 설치본에서 6주차 후보 비교

- [ ] 기준본 경로를 기록하고 팔을 지지한 뒤 A의 기존 드라이버를 종료합니다. 기존 설정과 로그를 그대로 둡니다.
- [ ] A에서 **2번을 새 폴더로 다시 실행**합니다. 기존 GPU 설치와 같은 방법으로 설치와 검증을 마칩니다. 기존 후보 휠을 재사용하려면 같은 Jetson에서 이전에 빌드한 `bootstrap/vendor/wheels/gpu` 폴더만 복사할 수 있습니다. 가상환경은 복사하지 않습니다.
- [ ] 이 새 폴더에서 드라이버를 실행하거나 카메라를 등록하기 **전에** 아래 명령을 수행합니다.

```bash
bash jetson.sh select-week6
pwd
bash jetson.sh driver
```

- [ ] 후보의 관절 영점·방향·관절 범위는 그대로이고 6축 속도 상한은 순서대로 1, 1, 1, 1.5, 2, 2 rad/s입니다. 제어 100 Hz와 발행 50 Hz는 설정값이며 실측 결과를 따로 확인합니다. 후보 준비 이동의 기본 비율은 6%입니다.
- [ ] B에서 **새 경로로 이동해 5~7번을 반복**합니다. 이전 카메라 검사 결과, 출발 ZIP, 준비 경로를 복사하지 않습니다. 후보의 반속 접근을 통과한 뒤에만 아래 정속 접근을 실행합니다.

```bash
bash jetson.sh trial approach --speed normal
```

- [ ] 다음 단계마다 7번과 같이 출발 자세와 같은 큐브 배치를 복원합니다. 단계가 성공했을 때만 다음 명령을 하나씩 실행합니다. 아래는 **각각 별도 회차**입니다.

| 확인할 단계 | B에서 실행할 명령 |
|---|---|
| 반속 집기·들기 | `bash jetson.sh trial lift` |
| 정속 집기·들기 | `bash jetson.sh trial lift --speed normal` |
| 반속 운반·해제 | `bash jetson.sh trial full` |
| 정속 운반·해제 | `bash jetson.sh trial full --speed normal` |

- [ ] 관절이 반대 방향으로 움직이거나 피드백이 끊기면 중단합니다. 기존 설정으로 복귀하려면 팔을 지지하고 후보 드라이버를 종료한 뒤 A와 B 모두 **기준 설치 폴더**로 이동합니다. 두 설치본의 드라이버를 동시에 실행하지 않습니다.

## 9. 30초 최종 평가

정속 전체 동작을 확인한 뒤에만 진행합니다. 반속 전체 진단의 최대 정책 구동 시간 120초와 과제 평가 시간을 구분합니다.

```bash
bash jetson.sh trial full --speed normal --evaluation
```

- [ ] 시작 Enter부터 준비 이동, 카메라 좌표 수집, 사전 궤적 검사, 위치 재확인, 집기·운반·해제·2초 유지까지 30초에 포함합니다.
- [ ] 기준점은 X 390 mm, Y 0 mm입니다. 50 × 50 mm 목표 영역 안에 큐브 밑면 전체가 들어가고 그리퍼가 완전히 해제된 상태로 2초 유지된 것을 실제로 확인했을 때만 `s`를 입력합니다. 29초에 도달해 2초를 다 채우지 못하면 실패입니다. 프로그램의 `completed`와 실제 과제 성공은 별도입니다.

## 10. 재부팅·오류 복구 및 기록 회수

- [ ] 재부팅하면 A와 B 모두 기존 설치 폴더로 이동합니다. 2번의 압축 해제나 setup을 반복할 필요가 없습니다. A에서 `bash jetson.sh verify` 통과 후 4번을 실행합니다. B에서는 5번의 관절·카메라 확인을 진행합니다. 장비와 출발 자세가 그대로이고 기존 경로가 있으면 6번의 `prepare --dry-run`부터 재개합니다.
- [ ] 정지 경로를 만들기 전이라면 6번 전체를 진행합니다. 카메라나 작업판이 이동했거나 장비가 바뀌었다면 기존 보정값과 경로를 재사용하지 않습니다.

| 보이는 결과 | 확인할 위치와 대응 |
|---|---|
| GPU 또는 NMS 오류 | `logs/gpu/`와 3번 확인 |
| `waiting_for_stable_pose` | 5번 benchmark와 debug에서 실제 프레임 간격·누락·yaw 확인 |
| 드라이버 설정 불일치 | 두 터미널의 `pwd`와 실행 프로필 비교 후 드라이버 하나만 재시작 |
| 준비 경로 또는 시작 자세 오류 | 기존 경로와 실측 출발 자세 비교, 필요하면 6번 재등록 |
| `driver_feasibility`에서 차단 | `first_issue`와 관절명 확인. 준비 이동은 이미 일어났을 수 있음 |
| 기록기 조기 종료·ROS 오류 | `attempt.json`, `recorder.log`, `drive.log`, A의 드라이버 로그 확인 |
| 허공 파지·낙하 | 측면 영상과 실패 구간·위치 편차를 남기고 전체 회차 회수 |

- [ ] 로그는 `logs/trial_단계_시각_고유값/`에 저장됩니다. `attempt.json`, `config/`, `environment.json`, `motion/*.jsonl`, `field_*.zip`, 영상 등 **생성된 파일을 포함해 회차 폴더 전체**를 회수합니다. ROS 피드백 전 중단, 강제 전원 차단 등은 ZIP이나 일부 기록이 없을 수 있습니다.
- [ ] Windows PowerShell에서 회수합니다. 공백 없는 자동 생성 경로를 사용합니다.

```powershell
Set-Location -LiteralPath 'C:\Users\hyunh\Desktop\3-2\임베실'
$jetson = Read-Host 'Jetson 계정@주소'
$trial = Read-Host 'Jetson에 표시된 회차 폴더 절대 경로'
New-Item -ItemType Directory -Force -Path .\JetsonCube-field | Out-Null
scp -r "${jetson}:$trial" .\JetsonCube-field\
```

- [ ] 노트북에서 V2 폴더의 `실물로그_분석및보정가이드.md`에 따라 분석합니다. 속도·위치 보정은 한 번에 하나씩 검토합니다. 보호 한계를 높여 차단을 우회하지 않습니다.

## 회차별 기록

| 확인 항목 | 기록 |
|---|---|
| 날짜·작업자·장비·설치 폴더 | |
| 기준/후보, 단계, 반속/정속 | |
| GPU·카메라 검사 및 실측 피드백 Hz | |
| 출발 ZIP·준비 경로·준비 소요 시간 | |
| 실제 및 인식 X·Y·yaw | |
| 접근·파지·운반·해제 시각과 2초 유지 | |
| 결과, 첫 실패 구간·오차·영상 파일명 | |
| 회차 폴더와 다음 시험에서 바꿀 항목 | |
