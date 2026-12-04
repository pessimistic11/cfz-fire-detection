#!/usr/bin/env bash
set -uo pipefail
TASK_ROOT=/root/autodl-tmp/metric-advancement_attempt2_20261003
RUN_ROOT="$TASK_ROOT/run_attempt2"
GPU_PY=/root/metric-advancement_runtime_attempt2_20261003/gpu/bin/python
cd "$TASK_ROOT/project" || exit 20
timeout --signal=TERM --kill-after=30s 19h "$GPU_PY" -m scripts.metric_advancement_20261002.runner train-detectors --run-root "$RUN_ROOT"
TASK_EXIT=$?
"$GPU_PY" - "$TASK_ROOT/matrix_exit_20261003.json" "$TASK_EXIT" <<'PY'
import json,sys,time
with open(sys.argv[1],'x') as f:
    json.dump({'exit_code':int(sys.argv[2]),'finished_at_unix':time.time(),
               'status':'COMPLETE' if int(sys.argv[2])==0 else 'ENGINEERING_STOP',
               'note':'No automatic rerun or model selection; preserve scene and recover. Instance billing remains active.'},f,indent=2)
PY
exit "$TASK_EXIT"
