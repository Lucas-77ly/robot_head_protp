#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"

# Optional local environment. Keep real keys in .env, not in git.
if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
  set +a
fi

BPU_MODEL="${HEAD_BPU_MODEL:-${PROJECT_ROOT}/bpu/yolov8-face_nashe_640x640_nv12.hbm}"
SERIAL_PORT="${HEAD_SERIAL_PORT:-/dev/ttyUSB0}"
YOLO_CONF="${HEAD_YOLO_CONF:-0.25}"
CAMERA_BACKEND="${HEAD_CAMERA_BACKEND:-orbbec}"
DETECTOR_BACKEND="${HEAD_DETECTOR_BACKEND:-bpu}"

python3 src/face_tracking_gui.py \
  --camera-backend "${CAMERA_BACKEND}" \
  --detector-backend "${DETECTOR_BACKEND}" \
  --bpu-model "${BPU_MODEL}" \
  --serial-port "${SERIAL_PORT}" \
  --yolo-conf "${YOLO_CONF}"
