#!/usr/bin/env bash
# Register measurements in this installation only. Neither command publishes targets.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
cmd="$1"; shift
mkdir -p logs/poses
launcher=(bash "$root/jetson.sh")
case "$cmd" in
    capture-start)
        [[ $# == 0 ]] || { echo "capture-start takes no arguments" >&2; exit 2; }
        run="$(mktemp -d "$root/logs/poses/start.XXXXXXXX")"
        echo "Capture directory: $run"
        "${launcher[@]}" profile status --wait-for-driver > "$run/driver.json"
        rig_id=$(/usr/bin/python3 -B -c 'import json;print(json.load(open("config/robot.v1.json"))["commissioning"]["rig_id"])')
        "${launcher[@]}" record --static --duration 5 --rig-id "$rig_id" \
            --robot-config config/robot.v1.json --calibration config/camera.json \
            --output "$run" 2>&1 | tee "$run/capture.log"
        files=("$run"/field_*.zip)
        [[ ${#files[@]} == 1 && -s "${files[0]}" ]] || { echo "Missing unique Field ZIP" >&2; exit 1; }
        echo "Start or waypoint ZIP: ${files[0]}"
        ;;
    make-route)
        [[ $# -ge 1 ]] || { echo "Usage: bash jetson.sh make-route START.zip [VIA.zip ...]" >&2; exit 2; }
        [[ ! -e config/preparation.json ]] || { echo "Route already exists. Archive the old route before registering a new one." >&2; exit 1; }
        args=(--start "$1" --robot-config config/robot.v1.json --driver-speeds config/driver-speeds.json)
        shift
        if (( $# )); then args+=(--waypoints "$@"); fi
        "${launcher[@]}" policy make_route.py "${args[@]}" --dry-run
        read -r -p '전 구간 작업판·팔·그리퍼·큐브 간격을 현장에서 확인한 근거 (미확인 시 Enter로 중단) > ' witness
        [[ -n "$witness" ]] || { echo "No route registered." >&2; exit 1; }
        "${launcher[@]}" policy make_route.py "${args[@]}" --verification-reference "$witness" --output config/preparation.json
        ;;
    *) exit 2 ;;
esac
