# 昇腾 910B：Qwen2-VL 两样本冒烟包

这不是正式训练包。它只验证官方实例是否能够在 `npu:0` 上完成
Qwen2-VL-2B 的 BF16 LoRA 模型加载、两次前向/反向传播和 Adapter 保存。
通过这一关后，再生成 1392 样本双种子正式包。

## 1. 解压并进入目录

把 ZIP 上传到 Jupyter 左侧文件栏当前目录（通常是 `/root/work`），然后执行：

```bash
cd /root/work
unzip -q ascend910b_qwen2vl_smoke_20260814.zip -d ascend910b_smoke
cd /root/work/ascend910b_smoke
```

## 2. 建立隔离的 Python 依赖层

平台自带 `transformers 4.36.1` 和 `peft 0.4.0` 早于本次 Qwen2-VL
训练所需版本。不要覆盖系统环境，也不要替换 `torch`/`torch-npu`；建立一个继承
系统 NPU 包的轻量 venv：

```bash
python -m venv --system-site-packages /root/work/venvs/qwen2vl-ascend
source /root/work/venvs/qwen2vl-ascend/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-cache-dir -r requirements-train-ascend-smoke.txt
python -c "import torch, torch_npu, transformers, peft, accelerate; from transformers import Qwen2VLForConditionalGeneration; print(torch.__version__, torch.npu.is_available(), transformers.__version__, peft.__version__, accelerate.__version__)"
```

预期依次看到 `2.4.0 True 4.49.0 0.14.0 1.2.1`。

## 3. 准备基础模型

本包很小，因此不包含约 4.1 GiB 的 Qwen2-VL-2B-Instruct 权重。把完整模型放到：

```text
/root/work/models/Qwen2-VL-2B-Instruct
```

目录内至少应有 `config.json`、`preprocessor_config.json`、
`tokenizer_config.json` 和一个或多个 `*.safetensors`。如果模型已经在平台缓存中，
运行脚本也会检查 `/root/hf_cache` 和 `/root/.cache/huggingface/hub` 的标准缓存路径。

不要安装 `bitsandbytes`，也不要替换平台自带的 `torch`/`torch-npu`。本次迁移使用
910B 的原生 BF16，不使用 CUDA 版 4-bit NF4。

如果实例可以访问 Hugging Face 镜像，可在刚才的 venv 中下载：

```bash
mkdir -p /root/work/models/Qwen2-VL-2B-Instruct
export HF_ENDPOINT=https://hf-mirror.com
hf download Qwen/Qwen2-VL-2B-Instruct \
  --local-dir /root/work/models/Qwen2-VL-2B-Instruct
```

下载完成后，环境探针应识别到大约 4.1 GiB 权重。

## 4. 运行

确认 venv 仍处于激活状态：

如果模型放在上述默认位置：

```bash
bash scripts/cloud/run_ascend910b_smoke.sh
```

如果模型在其他目录：

```bash
export QWEN_MODEL_PATH=/你的/完整模型目录
bash scripts/cloud/run_ascend910b_smoke.sh
```

## 5. 通过标准

终端最后应出现两行 `[PASS]`，并且运行目录中存在：

- `env_probe.json`：Python、依赖、NPU、模型目录和磁盘检查；
- `smoke.log`：包含 `resolved device -> npu:0` 和 2 个训练 step；
- `train/train_complete.json`：`device_used` 为 `npu:0`；
- `train/adapter/adapter_config.json`：LoRA Adapter 已保存；
- `npu_smi_before.txt`、`npu_smi_after.txt`：运行前后设备状态。

如失败，不要盲目升级环境。把 `env_probe.json` 和 `smoke.log` 下载回来，再按实际错误做最小修复。
