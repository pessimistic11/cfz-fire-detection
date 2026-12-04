#!/usr/bin/env bash
set -euo pipefail

RUN_NAME="qwen2vl_pilot_q1_no_neftune_20260715"
RUN_SCRIPT="/root/scripts/run_qwen2vl_pilot_q1_20260715.sh"
RUN_DIR="/root/runs/${RUN_NAME}"
LOG_PATH="/root/runs/${RUN_NAME}.log"
PID_PATH="/root/runs/${RUN_NAME}.pid"
EXIT_PATH="/root/runs/${RUN_NAME}.exit_code"

if [[ -d "${RUN_DIR}" ]]; then
  echo "REFUSE_EXISTING_RUN_DIR=${RUN_DIR}" >&2
  exit 20
fi

if [[ -f "${EXIT_PATH}" ]]; then
  echo "REFUSE_EXISTING_EXIT_CODE=${EXIT_PATH}" >&2
  exit 21
fi

if [[ -f "${PID_PATH}" ]]; then
  old_pid="$(cat "${PID_PATH}" || true)"
  if [[ "${old_pid}" =~ ^[0-9]+$ ]] && kill -0 "${old_pid}" 2>/dev/null; then
    echo "REFUSE_ACTIVE_PID=${old_pid}" >&2
    exit 22
  fi
  rm -f "${PID_PATH}"
fi

mkdir -p /root/runs
nohup /bin/bash "${RUN_SCRIPT}" </dev/null >"${LOG_PATH}" 2>&1 &
pid="$!"
printf "%s\n" "${pid}" >"${PID_PATH}"
sleep 2

if ! kill -0 "${pid}" 2>/dev/null; then
  echo "BACKGROUND_PROCESS_DIED=${pid}" >&2
  tail -n 80 "${LOG_PATH}" >&2 || true
  exit 23
fi

echo "Q1_BACKGROUND_STARTED_PID=${pid}"
echo "Q1_LOG=${LOG_PATH}"
