"""Send fixed signed actions to the Ascend bridge and read signed results."""
from __future__ import annotations

import argparse
import hmac
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ntfy_transport import NtfyTransport
from oss_bridge_protocol import ALLOWED_ACTIONS, add_signature, read_key, sign_message


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"bridge_id", "command_topic", "result_topic", "hmac_key_file"}
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"missing config fields: {', '.join(missing)}")
    return config


class BridgeClient:
    def __init__(self, config: dict[str, Any], config_path: Path):
        self.bridge_id = str(config["bridge_id"])
        key_path = Path(config["hmac_key_file"])
        if not key_path.is_absolute():
            key_path = config_path.parent / key_path
        self.key = read_key(key_path)
        self.transport = NtfyTransport(config["command_topic"], config["result_topic"])

    def send(self, action: str) -> str:
        if action not in ALLOWED_ACTIONS:
            raise ValueError("action is not permitted")
        job_id = uuid.uuid4().hex
        job = add_signature(
            {
                "schema_version": 1,
                "bridge_id": self.bridge_id,
                "job_id": job_id,
                "created_at": utc_now(),
                "action": action,
            },
            self.key,
        )
        self.transport.publish(self.transport.command_topic, job)
        return job_id

    def wait(self, job_id: str, timeout: int) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout
        cursor = "all"
        while time.monotonic() < deadline:
            for envelope in self.transport.poll(self.transport.result_topic, since=cursor):
                if envelope["cursor"]:
                    cursor = envelope["cursor"]
                result = envelope["payload"]
                if not isinstance(result, dict) or result.get("job_id") != job_id:
                    continue
                signature = str(result.get("signature", ""))
                if not signature or not hmac.compare_digest(signature, sign_message(result, self.key)):
                    raise ValueError("result signature is invalid")
                if result.get("bridge_id") != self.bridge_id:
                    raise ValueError("result bridge_id does not match")
                return result
            time.sleep(2)
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(".secrets/aihuanxin_ntfy_bridge.json"))
    parser.add_argument("action", choices=sorted(ALLOWED_ACTIONS))
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    config_path = args.config.resolve()
    client = BridgeClient(load_config(config_path), config_path)
    job_id = client.send(args.action)
    print(json.dumps({"job_id": job_id, "sent": True}, ensure_ascii=False))
    result = client.wait(job_id, args.timeout)
    if result is None:
        print(json.dumps({"job_id": job_id, "timeout": True}, ensure_ascii=False))
        return 3
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
