#!/usr/bin/env bash
# Start the existing foreground driver (startup attempts torque release).
# Only the read-only profile subscriber runs in the background.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -c /dev/ttyACM0 || ! -r /dev/ttyACM0 || ! -w /dev/ttyACM0 ]]; then
    echo '중단 | /dev/ttyACM0 접근 불가. 드라이버를 시작하지 않았습니다.' >&2
    exit 1
fi
mkdir -p logs/p1_diagnostics
driver_pid=$$
capture_feedback() {
    # exec below preserves the PID. Do not read from a different driver on startup failure.
    for ((i=0; i<100; i++)); do
        kill -0 "$driver_pid" 2>/dev/null || return 1
        if grep -Fzxq 'arm_driver.arm_io' "/proc/$driver_pid/cmdline" 2>/dev/null; then
            sleep 1
            kill -0 "$driver_pid" 2>/dev/null || return 1
            local folder
            folder=$(mktemp -d logs/p1_diagnostics/feedback_XXXXXXXX) || return 1
            bash jetson.sh profile feedback --seconds 5 > "$folder/feedback.tmp" || return 1
            kill -0 "$driver_pid" 2>/dev/null || return 1
            mv "$folder/feedback.tmp" "$folder/feedback.json" || return 1
            echo "관절 기록 완료 | $folder/feedback.json | 드라이버 실행 중"
            return 0
        fi
        sleep .1
    done
    return 1
}
echo '드라이버 시작 시 토크 해제를 시도합니다. 관절 기록 후에도 드라이버는 실행됩니다.'
(capture_feedback || echo '관절 기록 실패 | 드라이버 상태를 확인하세요. 자동 재시작하지 않습니다.' >&2) &
exec bash jetson.sh driver
