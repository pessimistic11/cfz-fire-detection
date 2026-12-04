# HTTPS 受限终端桥接器

该方案用于官方训练平台没有 SSH、且公网 OSS endpoint 不可用的情况。远端进程通过 `https://ntfy.sh` 轮询高强度随机主题，仅接收经过 HMAC 验证的固定动作。

## 传输边界

- 允许动作仍只有：`status`、`run_smoke`、`tail_log`、`list_artifacts`、`stop_own_job`、`shutdown_bridge`。
- 不接受命令字符串、路径参数、环境变量或任意 Python/Shell。
- 不上传官方数据、模型、训练产物和环境变量。
- 返回内容只包括脱敏后的 NPU 状态、桥接器自有日志尾部、以及桥接器自有产物的路径/大小。
- 单条消息小于 3900 字节，旧任务超过 15 分钟后拒绝执行，任务 ID 防重放。
- `.secrets/aihuanxin_ntfy_bridge_private_20260817.zip` 包含控制密钥和两张非正式训练冒烟图片，只能上传到当前官方实例，禁止公开分享或提交 Git。

## 远端一次性启动

将私有压缩包上传至 `/root/work` 后，在官方终端执行：

```bash
cd /root/work
mkdir -p ntfy_bridge
unzip -q aihuanxin_ntfy_bridge_private_20260817.zip -d ntfy_bridge
chmod 600 /root/work/ntfy_bridge/bridge_config.json /root/work/ntfy_bridge/bridge_hmac.key

nohup /root/work/venvs/qwen2vl-ascend/bin/python -u \
  /root/work/ntfy_bridge/scripts/cloud/ntfy_restricted_bridge.py \
  --config /root/work/ntfy_bridge/bridge_config.json \
  > /root/work/ntfy_bridge.log 2>&1 &
```

检查启动：

```bash
tail -n 30 /root/work/ntfy_bridge.log
```

## 本地调用

```powershell
python scripts/cloud/ntfy_bridge_client.py status
python scripts/cloud/ntfy_bridge_client.py run_smoke
python scripts/cloud/ntfy_bridge_client.py tail_log
```
