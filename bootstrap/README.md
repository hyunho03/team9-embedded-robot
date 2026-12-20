# Jetson 실행 환경

실습에서 사용한 ARM64 Jetson, Ubuntu 22.04, ROS 2 Humble, 시스템 Python 3.10을 대상으로 한다. GPU 비전에는 해당 JetPack과 호환되는 NVIDIA PyTorch 및 CUDA TorchVision이 필요하다. 실물 장비의 버전, 카메라 및 시리얼 포트는 현장 체크리스트에서 확인한다.

프로젝트 폴더를 복사한 뒤 폴더 안에서 다음을 실행한다. `setup`은 폴더에 준비한 휠과 아카이브를 사용하며 패키지 인덱스에 연결하지 않는다.

```bash
bash jetson.sh setup policy
bash jetson.sh setup driver
bash jetson.sh setup vision
bash jetson.sh verify
```

설치 경로가 바뀌면 새 위치에서 `setup`을 다시 실행한다. 생성된 `.runtime/`의 Python 가상환경에는 설치 시의 절대 경로가 들어간다.

## 시스템 및 로컬 패키지

- 공식 ROS 2 Humble Patch 15 ARM64 Jammy 아카이브를 `bootstrap/vendor/`에서 제공한다. `setup driver`가 SHA-256을 검증하고 `bootstrap/vendor/ros/`에 압축을 푼 뒤 폴더 내 `local_setup.bash`를 사용한다. Ubuntu 22.04의 시스템 Python 3.10, 가상환경 모듈, 플랫폼 네이티브 라이브러리가 전제다. 설치와 검사는 오프라인이며, 누락된 시스템 라이브러리는 오류로 표시된다. 검사는 모터를 사용하지 않고 ROS 메시지 로딩과 Fast DDS 노드 생성까지 확인한다. [공식 릴리스와 체크섬](https://github.com/ros2/ros2/releases/expanded_assets/release-humble-20260914) · [Ubuntu 바이너리 OS 의존성](https://github.com/ros2/ros2_documentation/blob/humble/source/Installation/Alternatives/Ubuntu-Install-Binary.rst)
- 아카이브가 없는 경우 `/opt/ros/humble/setup.bash`를 사용할 수 있다. 실습 Jetson의 ROS 기본 설치본을 쓸 때는 `bash jetson.sh import-ros "$HOME/ros2_base/install"`로 한 번 복사하고 `setup driver`로 로드를 확인한다. 복사본의 `local_setup.bash`만 불러오므로 기존 ROS 폴더의 setup을 실행할 필요가 없다. 절대 경로나 외부 빌드 경로에 의존하는 ROS 설치라면 이 복사 방식으로 이식되지 않을 수 있다.
- 정책용 휠은 `bootstrap/vendor/wheels/policy/`에 둔다. 기본 CPython 3.10으로 설치한다. 호환되는 Python 3.11이 준비돼 있다면 `JETSON_POLICY_BASE_PYTHON=/usr/bin/python3.11 bash jetson.sh setup policy`로 정책만 별도 버전을 쓸 수 있다.
- Feetech SDK와 의존 휠은 `bootstrap/vendor/wheels/driver/`에서 설치한다. `config/driver.joints.yaml`은 팀에서 사용한 수업용 `joints.yaml` 원본이며 드라이버 실행과 현장 로그에 공통으로 사용된다. 설정의 장치 포트를 실제 연결과 대조한다.
- `config/robot.v1.json`은 확인된 ROS·`motion_001` 관절각의 일치를 등록하고 드라이버 및 `config/camera.json`의 해시를 기록한다. `config/driver-speeds.json`은 동봉 드라이버의 제어 주기 및 6축 속도 상한이다.

## 비전 환경

먼저 `bash jetson.sh inspect-gpu`로 L4T, Python ABI, CUDA 및 Torch 정보를 확인한다. 7주차 실습 기준은 NVIDIA PyTorch 2.4 계열, CUDA 12.2, 해당 Torch에 맞춰 빌드한 TorchVision 0.19.0이다. JetPack 버전별 호환 패키지와 시스템 공유 라이브러리는 NVIDIA 문서를 참고한다. [Jetson PyTorch 호환 표](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html) · [NVIDIA 설치 문서](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/)

`bash jetson.sh setup vision`은 프로젝트 안에 별도 Python 환경을 만들고 동봉 휠로 Ultralytics와 지원 패키지를 오프라인 설치한다. Jetson 시스템의 Torch와 TorchVision을 사용할 수 있으며, 별도로 확보한 호환 GPU 휠이 있다면 `bootstrap/vendor/wheels/gpu/`에 패키지당 하나씩 둔다. 이 디렉터리에 둔 휠을 우선 사용하고 설치 시 파일명과 SHA-256을 기록한다. JetPack의 CUDA 라이브러리와 카메라 서비스는 호스트에서 로드한다.

같은 장비의 별도 환경에 이미 작동하는 GPU 패키지가 있다면 처음 한 번만 아래처럼 복사한다. 경로에는 실제 해당 환경의 Python 실행 파일을 입력한다. 복사본으로 CUDA 검사를 다시 수행한다.

```bash
bash jetson.sh setup vision --import-from /absolute/path/to/working-venv/bin/python
```

설치 및 `bash jetson.sh verify-gpu`는 CUDA 텐서 연산, CUDA NMS, 동봉 YOLO 모델의 `cuda:0` 추론을 검사한다. 성공하면 `.runtime/vision/device`와 `.runtime/vision/gpu-verified.json`을 만든다. 실패는 `logs/gpu/`에 남고 실행 장치를 CPU로 자동 변경하지 않는다. 설치를 재시도하면 이전 환경은 `.runtime/vision.previous.*`로 보관한다.

시스템 OpenCV가 로드되면 우선 사용한다. 번들 OpenCV 또는 시스템 OpenCV에서 CSI를 열 수 없는 경우 비전 코드는 Jetson의 `gst-launch-1.0`과 `nvarguscamerasrc`로 재시도한다. 저장 이미지에서 GPU 검사를 통과한 뒤 실제 카메라와 작업판을 현장 체크리스트에 따라 검증한다. [Jetson 실물 체크리스트](../JETSON_CHECKLIST_KO.md)

## ROS 확인이 실패할 때

`bash jetson.sh setup driver` 또는 `bash jetson.sh verify`의 첫 오류 메시지와 누락된 라이브러리 이름을 기록한다. `rclpy`의 Python 버전이 3.10인지, Fast DDS 관련 공유 라이브러리가 메세지에 누락됐는지 확인한다. Ubuntu 시스템 라이브러리가 빠진 경우 해당 장비에서 호환 패키지를 갖춘 뒤 실행하고, 기존의 정상 동작하는 ROS 기본 설치가 있다면 위 복사 명령으로 검증할 수 있다. 확인이 통과하기 전에는 드라이버를 시작하지 않는다.

## 장비 동작

`bash jetson.sh driver`는 폴더 내 드라이버를 포그라운드에서 실행한다. 드라이버 시작 시 서보 토크는 해제된다. 실제 움직임을 시작하는 단계에서 토크 서비스를 사용하고, 동작 중에는 명령과 관절값의 시각을 계속 검사한다. 최근 피드백이 끊기면 새 서보 명령을 중지한다. 피드백이 유효할 때 목표가 끊기거나 피드백이 복구되면 측정 자세 유지 명령을 시도한다. 시리얼 연결 자체가 끊기면 드라이버가 새 정지 명령을 서보에 전달할 수 없으므로 현장 정지 수단을 사용한다.

드라이버가 정상 종료하면 서보 토크를 해제한다. 종료 전에 팔을 지지해 토크 해제로 떨어지거나 작업판에 닿는 일이 없도록 한다.

`bash jetson.sh trial approach`, `bash jetson.sh trial lift`, `bash jetson.sh trial full`은 각 단계의 반속 현장 시험을 실행하고 별도 회차 폴더에 결과와 확보한 로그를 남긴다. 30초 평가는 체크리스트의 평가 명령으로 진행한다.

## V2 오프라인 빌드 자료

기본 설치는 Jetson의 GPU 환경을 확인한다. CUDA torchvision이 없다면 터미널 가이드 3번의 `bash jetson.sh build-gpu`로 새 로컬 휠을 만든다. 시스템 라이브러리와 개발 헤더는 장비에 있어야 한다. 성공한 뒤 `setup vision`과 `verify`를 다시 실행한다.

- [NVIDIA JetPack 6.0 배포처](https://developer.download.nvidia.com/compute/redist/jp/v60/pytorch/)의 CPython 3.10 ARM64 Torch 2.4.0a0 nv24.05(CUDA 12.2)를 설치 대안으로 동봉한다. [NVIDIA의 Jetson 설치 전제](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html)를 확인한다.
- [PyTorch Vision v0.19.0](https://github.com/pytorch/vision/releases/tag/v0.19.0)의 소스와 빌드 도구 wheel, ninja, setuptools를 포함한다. 빌드 결과는 이 설치본이 사용하는 `bootstrap/vendor/wheels/gpu/`에 저장된다.
- GPU 작업에서 다른 실습 폴더를 source하지 않는다. 모델, 비전 설정, 관련 패키지나 드라이버가 바뀌면 GPU 검사와 현장 확인을 다시 한다.
