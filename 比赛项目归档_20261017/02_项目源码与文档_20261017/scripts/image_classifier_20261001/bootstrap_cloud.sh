#!/usr/bin/env bash
# bash bootstrap_cloud.sh BUNDLE OUTPUT BUDGET_STARTED_EPOCH STORAGE_ROOT
set -euo pipefail
bundle=$(realpath "$1")
run_dir=$(realpath -m "$2")
budget_started="$3"
storage_root=$(realpath "$4")
test -d "$storage_root"
case "$run_dir/" in "$storage_root/"*) ;; *) echo 'OUTPUT must be inside STORAGE_ROOT'; exit 2 ;; esac
test ! -e "$run_dir"
mkdir -p "$run_dir" "$storage_root/pip_tmp" "$storage_root/pip_cache"
export TMPDIR="$storage_root/pip_tmp" PIP_CACHE_DIR="$storage_root/pip_cache"
export UV_CACHE_DIR="$storage_root/uv_cache" UV_PYTHON_INSTALL_DIR="$run_dir/python_runtime" UV_PYTHON_BIN_DIR="$run_dir/python_bins"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$bundle"
# Preserve available reports even when installation fails; exclude env and cache.
finish() {
    code=$?
    trap - EXIT
    printf '%s\n' "$code" > "$run_dir/exit_code.txt"
    python3 -c 'import sys,time,json; json.dump({"exit_code":int(sys.argv[2]),"elapsed_seconds":time.time()-float(sys.argv[3])},open(sys.argv[1],"w"))' "$run_dir/setup_exit.json" "$code" "$budget_started"
    artifacts=()
    for name in results install.log install_report.json torch_install_report.json uv_install_report.json tests.log pipeline.log exit_code.txt setup_exit.json bundle_verification.json nvidia-smi.txt; do
        if test -e "$run_dir/$name"; then artifacts+=("$name"); fi
    done
    tar -czf "$run_dir/results.tar.gz" -C "$run_dir" "${artifacts[@]}"
    sha256sum "$run_dir/results.tar.gz" > "$run_dir/results.tar.gz.sha256"
    exit "$code"
}
trap finish EXIT
remaining=$(python3 -c 'import sys,time; print(int(float(sys.argv[1])+14400-time.time()))' "$budget_started")
test "$remaining" -gt 6000
test "$(df -PB1 "$storage_root" | awk 'NR==2 {print $4}')" -gt 16106127360
nvidia-smi > "$run_dir/nvidia-smi.txt"
timeout 3600 bash -c '
 set -euo pipefail
 if command -v python3.11 >/dev/null; then
     python311=$(command -v python3.11)
 else
     python3 -m venv "$1/bootstrap_env"
     "$1/bootstrap_env/bin/python" -m pip install --disable-pip-version-check uv==0.8.22 --report "$2/uv_install_report.json"
     "$1/bootstrap_env/bin/uv" python install 3.11.13
     python311=$("$1/bootstrap_env/bin/uv" python find --managed-python 3.11.13)
 fi
 "$python311" -m venv "$1/env"
 "$1/env/bin/python" -m pip install --disable-pip-version-check torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118 --report "$2/torch_install_report.json"
 "$1/env/bin/python" -m pip install --disable-pip-version-check -r "$3/requirements.txt" --report "$2/install_report.json"
 "$1/env/bin/python" -m pip check
' _ "$run_dir" "$run_dir" "$bundle" > "$run_dir/install.log" 2>&1
python_bin="$run_dir/env/bin/python"
"$python_bin" -B -m scripts.image_classifier_20261001.cli verify --bundle "$bundle" > "$run_dir/bundle_verification.json"
"$python_bin" -B -m pytest -q -p no:cacheprovider "$bundle/tests/test_image_classifier_20261001.py" > "$run_dir/tests.log" 2>&1
remaining=$(python3 -c 'import sys,time; print(int(float(sys.argv[1])+14400-time.time()-2400))' "$budget_started")
test "$remaining" -gt 2400
timeout "$remaining" "$python_bin" -B -m scripts.image_classifier_20261001.cloud --bundle "$bundle" --output "$run_dir/results" --budget-started "$budget_started" > "$run_dir/pipeline.log" 2>&1
