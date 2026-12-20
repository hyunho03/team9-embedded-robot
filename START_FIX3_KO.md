# 다른 Jetson에서 JetsonCube V2 Direct fix3 시험하기

**처음에는 1~3번만 진행한다.** GPU와 카메라 비교에는 로봇팔 연결, ROS 드라이버 실행, 토크 활성화가 필요 없다. 실물 직접 접근은 4~6번에서 별도로 진행한다.

이 ZIP은 12월 15일 실물 시험 당시의 Python 3.10 수정본과 Direct fix3를 합쳤다. 이전 패치, fix4 화면 표시 기능, 6주차 속도 후보를 추가 적용하지 않는다. ZIP 안의 이전 설치 가이드보다 이 문서를 우선한다.

## 1. 터미널 A · 새 설치 폴더 만들기

- [ ] `JetsonCube_V2_Direct_fix3_clean.zip` 하나를 새 장비의 홈 폴더로 복사한다. 이전 Jetson의 가상환경, 검사 통과 파일, 준비 경로는 복사하지 않는다. 수업 폴더를 source할 필요 없다.
- [ ] 새 Bash 터미널에서 아래 환경을 확인한다. 기존 대상은 ARM64, Ubuntu 22.04, 시스템 Python 3.10이다. 버전이 다르면 우선 출력 내용을 확인하고 설치를 보류한다.

```bash
uname -m
cat /etc/os-release
/usr/bin/python3 --version
head -n 1 /etc/nv_tegra_release
df -h "$HOME"
```

- [ ] 비어 있는 새 폴더에 압축을 해제한다. 아래 블록이 성공하면 마지막에 표시되는 설치 경로를 기록한다. 압축 해제에 별도 zip 명령은 필요 없다.

```bash
install_dir=$(mktemp -d "$HOME/JetsonCubeFix3.XXXXXXXX") &&
  /usr/bin/python3 -m zipfile -e "$HOME/JetsonCube_V2_Direct_fix3_clean.zip" "$install_dir" &&
  cd "$install_dir/JetsonCube_V2" &&
  sha256sum --quiet -c SHA256SUMS &&
  mkdir -p app/runs &&
  pwd
```

해시 검사는 **설치 직후** 진행한다. 보정값을 직접 변경하면 초기 해시와 달라진다. 이 문서는 설치 폴더의 `START_FIX3_KO.md`에도 들어 있다.

## 2. 터미널 A · GPU 준비

- [ ] 아래 명령을 한 줄씩 실행한다. 기존 GPU 패키지가 호환되면 별도 빌드를 건너뛴다.

```bash
bash jetson.sh inspect-gpu
bash jetson.sh setup vision
```

- [ ] **CUDA용 Torch 또는 torchvision NMS 문제로 설치가 실패할 때만** 다음 두 줄을 실행한다. 다른 오류라면 `logs/gpu/`의 최신 로그부터 확인한다.

```bash
bash jetson.sh build-gpu &&
  bash jetson.sh setup vision
```

이전 장비에서 빌드한 대상은 CUDA용 torchvision 0.19.0이다. 이 ZIP에는 빌드 소스가 들어 있다. 새 장비에서 호환되는 NVIDIA Torch 2.4를 우선 사용한다. 동봉된 대체 Torch 휠은 L4T R36.3 및 CUDA 12.2에서만 사용하도록 제한돼 있다. 빌드에는 JetPack 개발 도구, nvcc, g++, Python 개발 헤더 등이 필요하다.

- [ ] 아래 검증이 성공하고 마지막 출력이 `0`인지 확인한다. 실패하면 다음 단계로 진행하지 않는다.

```bash
bash jetson.sh verify-gpu && cat .runtime/vision/device
```

## 3. 터미널 A · 로봇팔 없이 미검출 비교

- [ ] 같은 큐브 1개를 작업판 중앙의 기존 시험 위치 부근에 둔다. 가능하면 두 장비에서 같은 카메라, 케이블, 각도, 조명, 배치를 유지한다. 카메라를 쓰는 다른 프로그램을 닫는다.
- [ ] 아래 명령을 실행한다. 3회 비교할 때는 한 번 끝날 때마다 같은 명령을 다시 실행한다. 매회 별도 로그가 생긴다.

```bash
bash jetson.sh camera-benchmark --max-frames 100
```

| 회차 | inference_device | accepted_detections / frames | valid_fresh_poses | reasons | 로그 경로 |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |

- [ ] `cuda:0`, `status=passed`, `valid_fresh_poses > 0` 확인. 통과 기준은 유효 자세가 최소 1개라서 검출률과 반복 결과도 함께 비교한다.
- [ ] `no_cube`가 반복되면 아래 명령으로 추론 입력 영상을 저장한다. `accepted_detections`가 높은데 유효 자세가 없으면 `reasons`에서 위치 범위, 각도, 안정화 실패를 구분한다. 카메라나 배치까지 다르면 결과만으로 기기 고장을 확정할 수 없다.

```bash
bash jetson.sh camera-debug --max-frames 100
tar -czf "$HOME/JetsonCube_fix3_camera_$(date +%Y%m%d_%H%M%S).tar.gz" logs
```

단순 기기 비교는 여기서 끝난다. 카메라가 달라진 경우 기존 좌표의 정확도는 별도 검사한다.

## 4. 터미널 A · 전체 모델 및 카메라 검사

- [ ] 아래는 정책과 ROS를 설치하고 검증한다. 아직 로봇팔 드라이버는 실행하지 않는다. ROS 압축파일 검증과 해제에는 시간이 걸릴 수 있다.

```bash
bash jetson.sh setup policy &&
  bash jetson.sh setup driver &&
  bash jetson.sh verify
```

- [ ] 정책 214개 기준 기록, GPU 및 저장 이미지, ROS 확인이 모두 성공했는지 확인한다.
- [ ] 다른 카메라 또는 작업판이면 새 장비의 카메라와 로봇 베이스 관계를 먼저 확인한다. 초기값은 12월 15일 우리 조가 사용한 보정값이다. 이전 통과 기록은 포함하지 않았다. 아래 검사를 다시 진행한다.

```bash
bash jetson.sh camera-check
```

| 순서 | 큐브 중심 X (mm) | Y (mm) | 한 변의 yaw |
|---|---:|---:|---:|
| 1 | 270 | 0 | 0° |
| 2 | 300 | −45 | +26.565° |
| 3 | 300 | +45 | −26.565° |

- [ ] 세 점 모두 8 mm와 8° 이내로 통과해야 한다. 실패하면 실물 시험을 중단한다. 새 장비에서 별도로 측정한 호환 보정 JSON이 있는 경우에만 `config/camera.test.json`으로 저장하고 설치 폴더에서 `/usr/bin/python3 -B register_camera.py`를 실행한다. 이 도구는 후보 파일을 3점 검사하고 통과한 경우에만 카메라와 로봇 설정의 연결을 갱신한다. 실패 시 이전 검사 인증도 무효가 될 수 있다.

## 5. 터미널 A와 B · 로봇팔이 연결된 경우

- [ ] 로봇팔도 바뀌었다면 기존 `calibrated: true`는 새 팔의 검증 근거가 될 수 없다. 담당자와 해당 팔의 서보 ID, 순서, 영점, 부호, 범위, 속도, ROS와 정책의 관절 매핑을 확인한다. 설정이 다르거나 미확인 상태면 드라이버를 시작하지 않는다. 이전 팔의 동작 오차는 경로 시뮬레이션에만 사용되며 새 팔의 실제 오차를 보장하지 않는다.
- [ ] 같은 장비 설정이 확인되면 다른 제어 프로그램을 종료한다. 실습실 기동 절차에 따라 팔을 지지하고 실제 포트를 확인한다. 터미널 A에서 실행한 뒤 그대로 둔다.

```bash
pwd
ls -l /dev/ttyACM0
bash jetson.sh driver
```

- [ ] 터미널 B에서 첫 줄만 먼저 실행해 A에 표시된 절대 경로를 붙여 넣는다. 이후 아래 명령을 한 줄씩 실행한다.

```bash
read -r -p 'A의 설치 경로 > ' cube_dir
cd "$cube_dir" && pwd
bash jetson.sh profile status
bash jetson.sh profile feedback --seconds 5
```

- [ ] baseline 30 Hz 제어, 약 20 Hz 피드백, 6축 값과 설정 경로 일치를 확인한다. 작업판을 비우고 평소 접힌 출발 자세에서 새 회차를 기록한다.

```bash
bash jetson.sh capture-start
```

- [ ] 출력의 `Start or waypoint ZIP` 뒤 절대 경로를 아래 첫 줄의 입력 대기에 붙여 넣는다.

```bash
read -r -p '출발 자세 ZIP 경로 > ' start_zip
bash jetson.sh make-route "$start_zip"
```

경로 전체의 물리적 간격을 현장에서 확인했을 때만 확인 근거를 입력한다. 미확인 시 빈 Enter로 중단한다. fix3도 등록된 `config/preparation.json`을 검사한다. 준비 자세 이동 명령은 실행할 필요 없다.

## 6. 터미널 B · 직접 접근

- [ ] 큐브를 검사한 위치에 다시 놓는다. 아래 명령으로 모터 출력 없이 경로를 확인한다.

```bash
bash jetson.sh trial direct-check
```

- [ ] `Direct approach dry run passed` 및 `실행 상태 completed` 확인. 화면에 출력된 좌표와 실제 배치가 맞고 전 경로의 간격 및 현장 정지 수단을 확인한 경우에만 실물 시험으로 진행한다.

```bash
bash jetson.sh trial direct-hover
```

- [ ] 실제 로봇팔이 움직이는 단계다. 움직임을 승인할 때만 `MOVE`를 입력한다. 열린 그리퍼로 큐브 위까지 반속 접근한다. 하강, 집기, 운반은 수행하지 않는다. 실패하면 현장 결과와 `logs/trial_direct-hover_*` 폴더를 보존한다. 앞선 장비에서도 팔꿈치 정착 오차가 남았다.
