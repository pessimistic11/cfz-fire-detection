# 幻星官方 OSS 受限桥接器

这个桥接器用于在没有 SSH 的官方训练环境里，通过比赛平台已经支持的对象存储传递少量任务 JSON 和脱敏结果。它不是远程 Shell。

## 安全边界

- 只接受 `status`、`run_smoke`、`tail_log`、`list_artifacts`、`stop_own_job`、`shutdown_bridge` 六种固定动作。
- 不接受命令字符串、路径参数、环境变量、Python 代码或任意文件读取。
- `stop_own_job` 只能停止桥接器自己启动且通过命令行校验的冒烟进程。
- 结果最多 256 KiB，并自动遮盖常见 AccessKey、SecretKey、Token 和签名查询参数。
- 官方训练数据、模型权重和训练产物不会由桥接器下载到本机；`list_artifacts` 只返回桥接运行目录内的相对路径和大小。
- 每个任务和结果都使用独立 HMAC 密钥签名。HMAC 密钥不是 OSS SecretKey。

## 一次性准备

1. 本项目已将官方 MinIO Client 放在 `tools/minio/mc.exe`，并用官方 SHA-256 文件完成校验。
2. 在本机 PowerShell 运行下面的设置脚本。AccessKey 仅在当前 PowerShell 变量中短暂停留，SecretKey 隐藏输入；两者由 `mc` 保存到已被 Git 忽略的 `.secrets/mc`。

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/cloud/setup_local_oss_bridge.ps1 `
     -Endpoint 'https://REPLACE_OFFICIAL_ENDPOINT' `
     -Bucket 'REPLACE_BUCKET'
   ```

3. 脚本会生成 `.secrets/bridge_hmac.key` 和 `.secrets/aihuanxin_oss_bridge.json`。把它最后显示的 HMAC 值写入远端 `/root/work/.codex_bridge_hmac`，执行 `chmod 600 /root/work/.codex_bridge_hmac`。HMAC 不是 OSS SecretKey。
4. 上传 `dist/aihuanxin_oss_restricted_bridge_20260814.zip` 到 `/root/work`，解压到一个新目录。压缩包不包含任何密钥、模型权重或正式比赛数据。

本机和远端必须指向同一个对象存储路径。例如：

```text
aihuanxin/my-bucket/codex-bridge/fire-detection-910b
oss/my-bucket/codex-bridge/fire-detection-910b
```

二者的 alias 名可以不同，后面的 bucket/prefix 必须相同。

## 远端启动

下面的路径对应当前已经确认的官方环境；`REMOTE_BASE` 需要换成真实 bucket/prefix：

```bash
cd /root/work
mkdir -p ascend_oss_bridge
unzip -q aihuanxin_oss_restricted_bridge_20260814.zip -d ascend_oss_bridge
cd /root/work/ascend_oss_bridge

nohup /root/work/venvs/qwen2vl-ascend/bin/python -u \
  scripts/cloud/oss_restricted_bridge.py \
  --bridge-id fire-detection-910b \
  --remote-base 'oss/REPLACE_BUCKET/codex-bridge/fire-detection-910b' \
  --hmac-key-file /root/work/.codex_bridge_hmac \
  --workspace /root/work/ascend_oss_bridge \
  --state-dir /root/work/codex_oss_bridge \
  --model-path /root/work/models/Qwen2-VL-2B-Instruct-ms \
  --python-bin /root/work/venvs/qwen2vl-ascend/bin/python \
  > /root/work/codex_oss_bridge.log 2>&1 &
```

检查启动日志：

```bash
tail -n 30 /root/work/codex_oss_bridge.log
```

## 本机调用

```powershell
python scripts/cloud/oss_bridge_client.py --config .secrets/aihuanxin_oss_bridge.json send status --wait
python scripts/cloud/oss_bridge_client.py --config .secrets/aihuanxin_oss_bridge.json send run_smoke --wait
python scripts/cloud/oss_bridge_client.py --config .secrets/aihuanxin_oss_bridge.json send tail_log --wait
```

停止桥接器自己启动的冒烟任务：

```powershell
python scripts/cloud/oss_bridge_client.py --config .secrets/aihuanxin_oss_bridge.json send stop_own_job --wait
```

关闭轮询桥接器：

```powershell
python scripts/cloud/oss_bridge_client.py --config .secrets/aihuanxin_oss_bridge.json send shutdown_bridge --wait
```
