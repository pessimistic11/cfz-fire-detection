#!/usr/bin/env bash
# Monitor one or more Qwen RUN_IDs every five minutes until all exit-code files exist.
set -euo pipefail
test "$#" -ge 1 || { echo "usage: $0 RUN_ID [RUN_ID ...]" >&2; exit 2; }

while true; do
  timestamp="$(date --iso-8601=seconds)"
  echo "=== $timestamp ==="
  all_done=1
  nvidia-smi --query-gpu=index,temperature.gpu,utilization.gpu,memory.used,memory.total \
    --format=csv,noheader,nounits || true
  for run_id in "$@"; do
    log="/root/runs/$run_id.log"
    pid_file="/root/runs/$run_id.pid"
    exit_file="/root/runs/$run_id.exit_code"
    pid="$(cat "$pid_file" 2>/dev/null || true)"
    if test -f "$exit_file"; then
      echo "RUN=$run_id STATUS=done EXIT=$(cat "$exit_file") PID=$pid"
    else
      all_done=0
      if test -n "$pid" && kill -0 "$pid" 2>/dev/null; then status=running; else status=missing_process; fi
      mtime="$(stat -c %y "$log" 2>/dev/null || echo missing)"
      step="$(grep -Eo 'global_step[^0-9]*[0-9]+' "$log" 2>/dev/null | tail -1 || true)"
      echo "RUN=$run_id STATUS=$status PID=$pid LOG_MTIME=$mtime STEP=${step:-unknown}"
      tail -n 3 "$log" 2>/dev/null || true
    fi
  done
  test "$all_done" -eq 0 || exit 0
  sleep 300
done
