#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$1"
RUNTIME_ROOT="$2"
mkdir "$RUNTIME_ROOT"
sha256sum /root/autodl-tmp/fire-dino-20261001/python311_linux.tar.gz > "$TASK_ROOT/python_archive_sha256_20261003.txt"
test "$(cut -d ' ' -f1 "$TASK_ROOT/python_archive_sha256_20261003.txt")" = '511ceceeff184ad742a35583755f5070c0274cc0f0bb5c9218abd939240a2146'
tar -xzf /root/autodl-tmp/fire-dino-20261001/python311_linux.tar.gz -C "$RUNTIME_ROOT"
"$RUNTIME_ROOT/python/bin/python3.11" -m venv "$RUNTIME_ROOT/gpu"
"$RUNTIME_ROOT/python/bin/python3.11" -m venv "$RUNTIME_ROOT/cpu"
export PIP_CACHE_DIR="$RUNTIME_ROOT/pip_cache"
"$RUNTIME_ROOT/gpu/bin/python" -m pip install --report "$TASK_ROOT/torch_install_report_20261003.json" torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
"$RUNTIME_ROOT/gpu/bin/python" -m pip install --report "$TASK_ROOT/gpu_install_report_20261003.json" numpy==2.4.4 Pillow==12.2.0 opencv-python==4.13.0.92 scipy==1.17.1 scikit-learn==1.9.0 ultralytics==8.4.78 ultralytics-thop==2.0.20 transformers==4.57.6 tokenizers==0.22.2 safetensors==0.8.0 huggingface-hub==0.36.2 polars==1.42.0 psutil==7.2.2 PyYAML==6.0.3 requests==2.34.2 six==1.17.0 matplotlib==3.11.0 pandas==3.0.3
"$RUNTIME_ROOT/cpu/bin/python" -m pip install --report "$TASK_ROOT/cpu_install_report_20261003.json" numpy==1.26.4 scipy==1.13.1 scikit-learn==1.5.2 Pillow==11.3.0 pytest==8.3.5
"$RUNTIME_ROOT/gpu/bin/python" -m pip check
"$RUNTIME_ROOT/cpu/bin/python" -m pip check
"$RUNTIME_ROOT/gpu/bin/python" -m pip freeze > "$TASK_ROOT/gpu_freeze_20261003.txt"
"$RUNTIME_ROOT/cpu/bin/python" -m pip freeze > "$TASK_ROOT/cpu_freeze_20261003.txt"
"$RUNTIME_ROOT/gpu/bin/python" -c 'import torch; torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;assert torch.cuda.is_available();x=torch.ones(32,32,device="cuda");assert torch.isfinite(x@x).all();print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0),"CUDA_FORWARD_PASS")'
printf 'COMPLETE\n' > "$TASK_ROOT/install_status_20261003.txt"
