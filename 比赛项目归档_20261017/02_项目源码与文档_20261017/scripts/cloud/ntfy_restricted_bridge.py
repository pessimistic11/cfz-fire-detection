"""Run the fixed Ascend bridge over signed HTTPS control messages.

Only allowlisted actions and compact, sanitized results cross the relay.  The
bridge does not expose a shell or transfer model/data files.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from ntfy_transport import MAX_WIRE_BYTES, NtfyTransport
from oss_bridge_protocol import (
    add_signature,
    read_key,
    sanitize_text,
    validate_job_freshness,
)
from oss_restricted_bridge import RestrictedBridge, utc_now


def compact_result(result: dict[str, Any], key: bytes) -> dict[str, Any]:
    compact = {name: value for name, value in result.items() if name != "signature"}
    data = compact.get("data")
    if isinstance(data, dict):
        data = dict(data)
        if isinstance(data.get("npu_smi"), str):
            data["npu_smi"] = sanitize_text(data["npu_smi"], limit=1800)
        if isinstance(data.get("tail"), str):
            tail = sanitize_text(data["tail"], limit=2200)
            data["tail"] = tail[-2200:]
        if isinstance(data.get("artifacts"), list) and len(data["artifacts"]) > 30:
            data["artifacts"] = data["artifacts"][:30]
            data["artifacts_truncated"] = True
        compact["data"] = data
    compact = add_signature(compact, key)
    if len(json.dumps(compact, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) <= MAX_WIRE_BYTES:
        return compact
    fallback = {
        name: value
        for name, value in compact.items()
        if name in {"schema_version", "bridge_id", "job_id", "action", "started_at", "finished_at", "ok"}
    }
    fallback["data"] = {
        "transport_truncated": True,
        "summary": "The full result exceeded the relay message limit. Request tail_log again for a bounded view.",
    }
    return add_signature(fallback, key)


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "bridge_id",
        "command_topic",
        "result_topic",
        "hmac_key_file",
        "workspace",
        "state_dir",
        "model_path",
        "python_bin",
    }
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"missing config fields: {', '.join(missing)}")
    return config


def run(config_path: Path, poll_seconds: float) -> int:
    config_path = config_path.resolve()
    config = load_config(config_path)
    key_path = Path(config["hmac_key_file"])
    if not key_path.is_absolute():
        key_path = config_path.parent / key_path
    key = read_key(key_path)
    transport = NtfyTransport(config["command_topic"], config["result_topic"])
    bridge = RestrictedBridge(
        bridge_id=config["bridge_id"],
        workspace=Path(config["workspace"]),
        state_dir=Path(config["state_dir"]),
        model_path=Path(config["model_path"]),
        python_bin=Path(config["python_bin"]),
        key=key,
    )
    cursor = str(bridge.state.get("ntfy_cursor") or "all")
    while not bridge.shutdown_requested:
        try:
            messages = transport.poll(transport.command_topic, since=cursor)
        except Exception as exc:
            print(f"[{utc_now()}] relay poll failed: {sanitize_text(str(exc), 1000)}", flush=True)
            time.sleep(poll_seconds)
            continue
        for envelope in messages:
            if envelope["cursor"]:
                cursor = envelope["cursor"]
                bridge.state["ntfy_cursor"] = cursor
                bridge._save_state()
            job = envelope["payload"]
            if not isinstance(job, dict):
                continue
            try:
                validate_job_freshness(job)
                result = compact_result(bridge.process(job), key)
                transport.publish(transport.result_topic, result)
                print(f"[{utc_now()}] processed {job['job_id']} action={job['action']}", flush=True)
            except Exception as exc:
                print(f"[{utc_now()}] rejected relay message: {sanitize_text(str(exc), 1000)}", flush=True)
        time.sleep(poll_seconds)
    print(f"[{utc_now()}] HTTPS bridge shutdown complete", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=3.0)
    args = parser.parse_args()
    if not 2 <= args.poll_seconds <= 30:
        parser.error("--poll-seconds must be between 2 and 30")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    raise SystemExit(run(arguments.config, arguments.poll_seconds))
