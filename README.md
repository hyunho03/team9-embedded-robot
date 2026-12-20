# Jetson Cube 시연

저장된 HOME에서 큐브 한 개의 위치와 회전을 인식하고 READY를 거쳐 열린 집게로 PREGRASP에 정지한다.
닫기, 인양, 운반은 시연에 포함하지 않는다.

기존 젯슨의 설치 위치는 `/home/tue/JetsonCubeFix7/JetsonCube_V2`이다. 자세 기록에 절대 경로가 있으므로 그대로 유지한다.
기존 장비의 드라이버와 실행 환경이 필요하다. 가상환경과 오프라인 설치 패키지는 포함하지 않는다.
높이 보정은 `logs/pick_etlpuy7z`의 17.092 mm, XY 보정은 (10.0, 0.0) mm, Z 미세 조정은 +3 mm다.
Git 복제 시 파일 시간이 바뀌므로 회차를 명시한다.

드라이버가 실행 중이고 팔이 저장된 HOME에 있을 때 터미널 B에서 실행한다.

```bash
cd /home/tue/JetsonCubeFix7/JetsonCube_V2
bash jetson.sh driver-python random_pregrasp.py --height-from "$PWD/logs/pick_etlpuy7z" --offset 10.0 0.0 --z-mm 3 --execute
```

인식값, 동작 공간과 정지 수단을 확인한 뒤 APPROACH를 입력한다.
PREGRASP에서 RETREAT 안내가 뜨면 Enter로 종료한다. 자동 복귀와 토크 해제는 없다.
