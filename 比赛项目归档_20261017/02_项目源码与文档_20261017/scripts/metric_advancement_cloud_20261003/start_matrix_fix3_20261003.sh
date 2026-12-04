#!/usr/bin/env bash
# Run only after human confirmation of the recorded 30-yuan GPU stage cap.
set -euo pipefail
TASK_ROOT=/root/autodl-tmp/metric-advancement_attempt2_20261003
RUN_ROOT="$TASK_ROOT/run_attempt2"
GPU_PY=/root/metric-advancement_runtime_attempt2_20261003/gpu/bin/python
if [[ "${1:-}" != '--confirmed-gpu-cap-30' && "${1:-}" != '--preflight-only' ]]; then
  echo 'PENDING_AUTHORIZATION: confirm 30-yuan GPU cap; storage separately charged.' >&2
  exit 27
fi
test ! -e "$TASK_ROOT/matrix_launch_20261003.json"
test ! -e "$TASK_ROOT/matrix_20261003.log"
"$GPU_PY" - "$RUN_ROOT" <<'PY'
import hashlib,json,shutil,sys
from pathlib import Path
r=Path(sys.argv[1])
for stage in ['freeze','extract-semantic','fit-heads']:
    assert json.loads((r/'status'/f'{stage}.json').read_text())['status']=='COMPLETE',stage
sha=hashlib.sha256((r/'protocol/frozen_protocol.json').read_bytes()).hexdigest()
assert sha=='a8d681676197bf58a6acc29513ba28d124e1bda4dda89665fc3e2555965bc573'
frozen=json.loads((r/'protocol/frozen_protocol.json').read_text())
project=r.parent/'project'
for name,expected in frozen['code_hashes'].items():
    assert hashlib.sha256((project/'scripts/metric_advancement_20261002'/name).read_bytes()).hexdigest()==expected,name
for rel,expected in frozen['environment_lock_files'].items():
    assert hashlib.sha256((r/rel).read_bytes()).hexdigest()==expected,rel
sys.path.insert(0,str(project))
from scripts.metric_advancement_20261002.freeze import verify_freeze_chain,_library_source_hashes
assert verify_freeze_chain(r)['ok']
assert _library_source_hashes()==frozen['library_source_hashes']
assert shutil.disk_usage(r).free>=60*1024**3,'Free disk below 60GiB'
print('MATRIX_PREFLIGHT_PASS',sha)
PY
if [[ "${1:-}" == '--preflight-only' ]]; then exit 0; fi
cd "$TASK_ROOT/project"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
nohup bash "$TASK_ROOT/deployment/matrix_job_20261003.sh" > "$TASK_ROOT/matrix_20261003.log" 2>&1 < /dev/null &
TASK_PID=$!
"$GPU_PY" - "$TASK_ROOT/matrix_launch_20261003.json" "$TASK_PID" <<'PY'
import json,sys,time
with open(sys.argv[1],'x') as f:
    json.dump({'pid':int(sys.argv[2]),'started_at_unix':time.time(),'gpu_rate_yuan_per_hour':1.45,
               'confirmed_gpu_cap_yuan':30,'training_timeout_hours':19,'storage_separately_charged':True,
               'note':'Job timeout does not stop instance billing; monitor must recover and stop instance'},f,indent=2)
PY
echo "MATRIX_STARTED pid=$TASK_PID log=$TASK_ROOT/matrix_20261003.log"
