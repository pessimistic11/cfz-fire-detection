"""Poll private OSS for signed, allowlisted jobs and publish sanitized results.

This process intentionally has no arbitrary command or file-read action.  It can
only operate the fixed Ascend smoke gate bundled with this repository.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from oss_bridge_protocol import (
    ProtocolError,
    add_signature,
    read_key,
    sanitize_text,
    validate_job,
    validate_remote_base,
)


JOB_NAME_RE = re.compile(r"^(?P<job_id>[a-f0-9]{32})\.json$")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class McStore:
    def __init__(self, mc_bin: str, remote_base: str):
        self.mc_bin = mc_bin
        self.remote_base = validate_remote_base(remote_base)

    def _run(self, *args: str, timeout: int = 60) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [self.mc_bin, *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def list_jobs(self) -> list[str]:
        completed = self._run("ls", "--json", f"{self.remote_base}/inbox")
        names: list[str] = []
        for line in completed.stdout.splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(item.get("key", "")).rstrip("/")
            name = Path(key).name
            if JOB_NAME_RE.fullmatch(name):
                names.append(name)
        return sorted(set(names))

    def download_job(self, name: str, destination: Path) -> None:
        if not JOB_NAME_RE.fullmatch(name):
            raise ValueError("unsafe job name")
        self._run("cp", f"{self.remote_base}/inbox/{name}", str(destination))

    def upload_result(self, job_id: str, source: Path) -> None:
        if not JOB_NAME_RE.fullmatch(f"{job_id}.json"):
            raise ValueError("unsafe result name")
        self._run("cp", str(source), f"{self.remote_base}/results/{job_id}.json")


class RestrictedBridge:
    def __init__(
        self,
        *,
        bridge_id: str,
        workspace: Path,
        state_dir: Path,
        model_path: Path,
        python_bin: Path,
        key: bytes,
    ):
        if not re.fullmatch(r"[A-Za-z0-9_.-]{3,64}", bridge_id):
            raise ValueError("invalid bridge_id")
        self.bridge_id = bridge_id
        self.workspace = workspace.resolve()
        self.state_dir = state_dir.resolve()
        self.run_root = (self.state_dir / "runs").resolve()
        self.model_path = model_path.resolve()
        self.python_bin = python_bin.resolve()
        self.key = key
        self.state_path = self.state_dir / "state.json"
        self.shutdown_requested = False
        self.state = self._load_state()
        self.run_root.mkdir(parents=True, exist_ok=True)

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return {"processed": [], "active_job": None}
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"processed": [], "active_job": None}
        state.setdefault("processed", [])
        state.setdefault("active_job", None)
        return state

    def _save_state(self) -> None:
        self.state["processed"] = self.state.get("processed", [])[-1000:]
        atomic_write_json(self.state_path, self.state)

    @staticmethod
    def _pid_exists(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except (OSError, ValueError):
            return False

    def _active(self) -> dict[str, Any] | None:
        active = self.state.get("active_job")
        if not active:
            return None
        pid = int(active.get("pid", -1))
        if not self._pid_exists(pid):
            active["running"] = False
        else:
            active["running"] = True
        return active

    def _status(self) -> dict[str, Any]:
        completed = subprocess.run(
            ["npu-smi", "info"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return {
            "active_job": self._active(),
            "npu_smi_returncode": completed.returncode,
            "npu_smi": sanitize_text(completed.stdout + completed.stderr, limit=64 * 1024),
        }

    def _run_smoke(self, job_id: str) -> dict[str, Any]:
        active = self._active()
        if active and active.get("running"):
            raise RuntimeError("a bridge-owned smoke job is already running")
        script = self.workspace / "scripts" / "cloud" / "run_ascend910b_smoke.sh"
        if not script.is_file():
            raise FileNotFoundError(f"fixed smoke runner is missing: {script}")
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"model directory is missing: {self.model_path}")
        run_dir = (self.run_root / job_id).resolve()
        if self.run_root not in run_dir.parents:
            raise RuntimeError("unsafe run directory")
        run_dir.mkdir(parents=True, exist_ok=False)
        log_path = run_dir / "bridge_smoke.log"
        environment = os.environ.copy()
        environment.update(
            {
                "QWEN_MODEL_PATH": str(self.model_path),
                "WORK_ROOT": "/root/work",
                "RUN_ROOT": str(run_dir / "smoke"),
                "PATH": f"{self.python_bin.parent}:{environment.get('PATH', '')}",
            }
        )
        log_handle = log_path.open("ab", buffering=0)
        try:
            process = subprocess.Popen(
                ["/usr/bin/env", "bash", str(script)],
                cwd=self.workspace,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_handle.close()
        active = {
            "job_id": job_id,
            "pid": process.pid,
            "running": True,
            "started_at": utc_now(),
            "log_path": str(log_path),
            "run_dir": str(run_dir),
        }
        self.state["active_job"] = active
        self._save_state()
        return active

    def _tail_log(self) -> dict[str, Any]:
        active = self._active()
        if not active:
            return {"active_job": None, "tail": ""}
        log_path = Path(active["log_path"]).resolve()
        if self.run_root not in log_path.parents:
            raise RuntimeError("stored log path escaped the bridge run root")
        if not log_path.is_file():
            tail = ""
        else:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            tail = "\n".join(lines[-200:])
        return {"active_job": active, "tail": sanitize_text(tail)}

    def _list_artifacts(self) -> dict[str, Any]:
        artifacts: list[dict[str, Any]] = []
        for path in sorted(self.run_root.rglob("*")):
            if path.is_file():
                artifacts.append(
                    {
                        "path": path.relative_to(self.run_root).as_posix(),
                        "bytes": path.stat().st_size,
                    }
                )
            if len(artifacts) >= 500:
                break
        return {"active_job": self._active(), "artifacts": artifacts}

    def _stop_own_job(self) -> dict[str, Any]:
        active = self._active()
        if not active or not active.get("running"):
            return {"stopped": False, "reason": "no bridge-owned job is running"}
        pid = int(active["pid"])
        cmdline_path = Path(f"/proc/{pid}/cmdline")
        cmdline = cmdline_path.read_bytes().replace(b"\0", b" ").decode("utf-8", errors="replace")
        expected_script = str(self.workspace / "scripts" / "cloud" / "run_ascend910b_smoke.sh")
        if expected_script not in cmdline:
            raise RuntimeError("PID ownership check failed; refusing to signal the process")
        os.killpg(pid, signal.SIGTERM)
        active["running"] = False
        active["stopped_at"] = utc_now()
        self._save_state()
        return {"stopped": True, "active_job": active}

    def execute(self, job: dict[str, Any]) -> dict[str, Any]:
        action = job["action"]
        if action == "status":
            return self._status()
        if action == "run_smoke":
            return self._run_smoke(job["job_id"])
        if action == "tail_log":
            return self._tail_log()
        if action == "list_artifacts":
            return self._list_artifacts()
        if action == "stop_own_job":
            return self._stop_own_job()
        if action == "shutdown_bridge":
            self.shutdown_requested = True
            return {"shutdown_requested": True, "active_job": self._active()}
        raise ProtocolError("action is not permitted")

    def process(self, job: dict[str, Any]) -> dict[str, Any]:
        validate_job(job, self.key, self.bridge_id)
        job_id = job["job_id"]
        if job_id in self.state.get("processed", []):
            raise ProtocolError("job_id was already processed")
        started_at = utc_now()
        self.state.setdefault("processed", []).append(job_id)
        self._save_state()
        try:
            data = self.execute(job)
            result = {"ok": True, "data": data}
        except Exception as exc:  # Publish a bounded diagnostic instead of crashing the bridge.
            result = {"ok": False, "error_type": type(exc).__name__, "error": sanitize_text(str(exc))}
        payload = {
            "schema_version": 1,
            "bridge_id": self.bridge_id,
            "job_id": job_id,
            "action": job["action"],
            "started_at": started_at,
            "finished_at": utc_now(),
            **result,
        }
        return add_signature(payload, self.key)


def run_loop(args: argparse.Namespace) -> int:
    key = read_key(args.hmac_key_file)
    store = McStore(args.mc_bin, args.remote_base)
    bridge = RestrictedBridge(
        bridge_id=args.bridge_id,
        workspace=args.workspace,
        state_dir=args.state_dir,
        model_path=args.model_path,
        python_bin=args.python_bin,
        key=key,
    )
    while not bridge.shutdown_requested:
        try:
            names = store.list_jobs()
        except Exception as exc:
            print(f"[{utc_now()}] poll failed: {sanitize_text(str(exc), 4096)}", flush=True)
            time.sleep(args.poll_seconds)
            continue
        for name in names:
            job_id = JOB_NAME_RE.fullmatch(name).group("job_id")  # type: ignore[union-attr]
            if job_id in bridge.state.get("processed", []):
                continue
            with tempfile.TemporaryDirectory(prefix="oss_bridge_") as temporary:
                job_path = Path(temporary) / name
                result_path = Path(temporary) / f"result-{name}"
                try:
                    store.download_job(name, job_path)
                    job = json.loads(job_path.read_text(encoding="utf-8"))
                    result = bridge.process(job)
                    atomic_write_json(result_path, result)
                    store.upload_result(job_id, result_path)
                    print(f"[{utc_now()}] processed {job_id} action={job['action']}", flush=True)
                except Exception as exc:
                    print(f"[{utc_now()}] rejected {name}: {sanitize_text(str(exc), 4096)}", flush=True)
        time.sleep(args.poll_seconds)
    print(f"[{utc_now()}] bridge shutdown complete", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge-id", required=True)
    parser.add_argument("--remote-base", required=True, help="mc alias path, e.g. oss/bucket/prefix")
    parser.add_argument("--hmac-key-file", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, default=Path("/root/work/codex_oss_bridge"))
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--python-bin", type=Path, required=True)
    parser.add_argument("--mc-bin", default="mc")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    args = parser.parse_args()
    if not 2 <= args.poll_seconds <= 60:
        parser.error("--poll-seconds must be between 2 and 60")
    return args


if __name__ == "__main__":
    raise SystemExit(run_loop(parse_args()))
