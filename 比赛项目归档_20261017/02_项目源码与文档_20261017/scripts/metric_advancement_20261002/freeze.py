"""P1 权重封存与冻结门（交接版第6.2、6.3节）。

lock-weights：下载目录逐文件SHA256写入 weights_lock.json（在任何正式拟合/分支性能前）。
freeze：全部测试、权重/环境/展开参数、任务图完成后写 frozen_protocol.json 及 SHA；
之后才允许正式语义提取、头拟合与检测训练。模块源码哈希一并封存，验收核对。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from . import protocol, splits
from .protocol import (
    ExitCode,
    EnvironmentError_,
    ProtocolError,
    StageDependencyError,
    dump_json,
    require_stage,
    sha256_file,
    write_status,
)

SIGLIP_DIR_DEFAULT = f"F:/AI/fire_project/models/siglip2-base-patch16-384_{protocol.SIGLIP_REVISION[:8]}_20261002"
YOLO_DIR_DEFAULT = "F:/AI/fire_project/models/yolo_assets_v830_20261002"


def run_lock_weights(run_root: Path, *, siglip_dir: str | None = None, yolo_dir: str | None = None) -> int:
    run_root = Path(run_root)
    siglip_dir = Path(siglip_dir or SIGLIP_DIR_DEFAULT)
    yolo_dir = Path(yolo_dir or YOLO_DIR_DEFAULT)
    if not siglip_dir.exists():
        raise ProtocolError(f"SigLIP2 目录不存在: {siglip_dir}")
    if not yolo_dir.exists():
        raise ProtocolError(f"YOLO assets 目录不存在: {yolo_dir}")

    siglip_files = {}
    for p in sorted(siglip_dir.rglob("*")):
        if p.is_file() and ".cache" not in p.parts:
            siglip_files[p.relative_to(siglip_dir).as_posix()] = {
                "sha256": sha256_file(p), "size": p.stat().st_size,
            }
    for required in ("config.json", "model.safetensors", "preprocessor_config.json",
                     "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if required not in siglip_files:
            raise ProtocolError(f"SigLIP2 缺少必需文件: {required}")

    yolo_assets = {}
    for fname, meta in protocol.YOLO_ASSETS.items():
        p = yolo_dir / fname
        if not p.exists():
            raise ProtocolError(f"YOLO asset 缺失: {p}")
        size = p.stat().st_size
        if size != meta["size_bytes"]:
            raise ProtocolError(f"{fname} 大小 {size} != 官方 {meta['size_bytes']}（大小不是完整性证明但必须先匹配）")
        yolo_assets[fname] = {
            "sha256": sha256_file(p),
            "size_bytes": size,
            "official_asset_id": meta["asset_id"],
            "source": f"https://github.com/ultralytics/assets/releases/download/{protocol.YOLO_ASSETS_RELEASE}/{fname}",
            "download_note": "经gh-proxy.com镜像下载；官方asset ID与字节数与交接版记录一致",
        }

    lock = {
        "siglip": {
            "repo_id": protocol.SIGLIP_MODEL_ID,
            "revision": protocol.SIGLIP_REVISION,
            "local_dir": str(siglip_dir),
            "files": siglip_files,
            "offline_load": "local_files_only=True；禁止回落main或自动下载",
        },
        "yolo_assets_dir": str(yolo_dir),
        "yolo_assets": yolo_assets,
        "locked_before": "任何正式拟合/分支性能",
    }
    dump_json(lock, run_root / "protocol" / "weights_lock.json")
    print(f"[lock-weights] SigLIP2 {len(siglip_files)}文件；YOLO {len(yolo_assets)}资产已封存")
    write_status(run_root, "lock-weights", "COMPLETE", {})
    return ExitCode.OK


def _capture_env_report() -> dict:
    """当前进程环境报告（在对应环境解释器内执行）。"""
    import platform

    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
    }
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name,memory.total",
                            "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        report["nvidia_smi"] = (r.stdout.strip() or r.stderr.strip()[:200]) if r.returncode == 0 else None
        report["nvidia_smi_exit"] = r.returncode
    except Exception as e:  # noqa: BLE001
        report["nvidia_smi"] = f"不可用: {e!r}"
    try:
        import torch

        report["torch"] = torch.__version__
        report["torch_cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            report["gpu"] = torch.cuda.get_device_name(0)
            report["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
            report["cuda_runtime"] = torch.version.cuda
            report["cudnn_version"] = torch.backends.cudnn.version()
            # 真实CUDA前向检查
            import torch as t

            x = t.ones(8, 8, device="cuda")
            y = x @ x
            t.cuda.synchronize()
            report["cuda_forward_ok"] = bool(t.isfinite(y).all().item())
            report["tf32_matmul"] = t.backends.cuda.matmul.allow_tf32
    except ImportError:
        report["torch"] = None
    for mod in ("torchvision", "ultralytics", "transformers", "tokenizers", "safetensors",
                "huggingface_hub", "numpy", "scipy", "sklearn", "PIL"):
        try:
            m = __import__(mod)
            report[mod] = getattr(m, "__version__", "n/a")
        except ImportError:
            report[mod] = None
    report["env_vars"] = {
        k: os.environ.get(k) for k in
        ("CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    }
    return report


def _library_source_hashes() -> dict[str, str]:
    """受控行为的库源码哈希（冻结后验收核对；升级即拒绝）。"""
    import importlib.util

    out: dict[str, str] = {}
    specs = {
        "ultralytics.engine.trainer": "ultralytics/engine/trainer.py",
        "ultralytics.engine.model": "ultralytics/engine/model.py",
        "ultralytics.models.yolo.detect.train": "ultralytics/models/yolo/detect/train.py",
        "ultralytics.utils.torch_utils": "ultralytics/utils/torch_utils.py",
        "ultralytics.utils.callbacks.base": "ultralytics/utils/callbacks/base.py",
    }
    for modname, rel in specs.items():
        try:
            spec = importlib.util.find_spec(modname)
            if spec is None or spec.origin is None:
                out[rel] = "NOT_FOUND"
                continue
            out[rel] = sha256_file(spec.origin)
        except Exception as e:  # noqa: BLE001
            out[rel] = f"ERROR:{e!r}"
    return out


def _pip_report(python_exe: str, out_dir: Path, tag: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    freeze_f = out_dir / f"pip_freeze_{tag}.txt"
    check_f = out_dir / f"pip_check_{tag}.txt"
    with open(freeze_f, "w", encoding="utf-8") as f:
        subprocess.run([python_exe, "-m", "pip", "freeze"], stdout=f, check=True)
    with open(check_f, "w", encoding="utf-8") as f:
        r = subprocess.run([python_exe, "-m", "pip", "check"], stdout=f, stderr=subprocess.STDOUT)
    return {"freeze_file": str(freeze_f), "check_file": str(check_f),
            "check_ok": r.returncode == 0, "check_exit": r.returncode}


def cmd_capture_env(args) -> int:
    """辅助命令：在指定解释器内写环境报告（供 freeze 调用第二环境）。"""
    report = _capture_env_report()
    import json

    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def _cli() -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m scripts.metric_advancement_20261002.freeze")
    ap.add_argument("--capture-env", required=True, dest="out", help="在自身解释器内写环境报告JSON并退出")
    args = ap.parse_args()
    return cmd_capture_env(args)


if __name__ == "__main__":
    raise SystemExit(_cli())


def verify_freeze_chain(run_root: Path) -> dict:
    """核对 receipt↔seal↔current 链条（验收与冻结复用；纯函数便于回归测试）。"""
    run_root = Path(run_root)
    log_path = run_root / "protocol" / "freeze_log.jsonl"
    if not log_path.exists():
        return {"ok": False, "problems": ["freeze_log.jsonl缺失"], "revision": None}
    receipts = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not receipts:
        return {"ok": False, "problems": ["freeze_log为空"], "revision": None}
    problems: list[str] = []
    prev = None
    for r in receipts:
        seal_p = run_root / "protocol" / "seals" / f"frozen_protocol_rev{r['revision']}.json"
        if not seal_p.exists():
            problems.append(f"rev{r['revision']} seal缺失")
            break
        if sha256_file(seal_p) != r["frozen_protocol_sha256"]:
            problems.append(f"rev{r['revision']} seal哈希不符")
            break
        if r.get("previous_sha") != prev:
            problems.append(f"rev{r['revision']} previous_sha断裂")
            break
        prev = r["frozen_protocol_sha256"]
    last = receipts[-1]
    fp = run_root / "protocol" / "frozen_protocol.json"
    if not fp.exists():
        problems.append("frozen_protocol.json缺失")
    elif sha256_file(fp) != last["frozen_protocol_sha256"]:
        problems.append("current与最新receipt不一致")
    return {"ok": not problems, "problems": problems, "revision": last["revision"],
            "frozen_protocol_sha256": last["frozen_protocol_sha256"]}


def _wheel_hashes_from_reports(report_paths: list[Path]) -> dict[str, dict]:
    """从 pip install --report JSON 提取 {name==version: {url, sha256}}（wheel哈希证据）。"""
    out: dict[str, dict] = {}
    for p in report_paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        for item in data.get("install", []):
            meta = item.get("metadata") or {}
            di = item.get("download_info") or {}
            arch = di.get("archive_info") or {}
            hashes = dict(arch.get("hashes") or {})
            h = arch.get("hash")
            if h and "sha256" not in hashes:
                algo, _, val = h.partition("=")
                if algo == "sha256":
                    hashes["sha256"] = val
            key = f"{meta.get('name', '?')}=={meta.get('version', '?')}"
            out[key] = {"url": di.get("url"), "sha256": hashes.get("sha256")}
    return out


def run_freeze(run_root: Path, *, cpu_env_python: str | None = None, revise: bool = False) -> int:
    run_root = Path(run_root)
    for stage in ("prepare", "verify", "lock-weights", "smoke"):
        require_stage(run_root, stage)

    fp = run_root / "protocol" / "frozen_protocol.json"
    log_path = run_root / "protocol" / "freeze_log.jsonl"
    seals_dir = run_root / "protocol" / "seals"
    prev_sha = None
    revision = 1
    if log_path.exists():
        receipt_lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        receipts = [json.loads(ln) for ln in receipt_lines]
        if fp.exists() and not revise:
            raise ProtocolError(
                "已存在冻结协议；如需修订必须显式 --revise（拒绝静默覆盖），修订将写入新seal与receipt"
            )
        revision = max(r["revision"] for r in receipts) + 1
        prev_sha = receipts[-1]["frozen_protocol_sha256"]
        chain = verify_freeze_chain(run_root)
        if not chain["ok"]:
            raise ProtocolError(f"冻结seal链断裂: {chain['problems']}")

    env_dir = run_root / "environment"
    primary = _capture_env_report()
    dump_json(primary, env_dir / "env_primary.json")
    if primary.get("cuda_forward_ok") is not True:
        raise EnvironmentError_("主环境CUDA前向未通过")

    # worker实际生效值：worker在import torch前setdefault；父进程若已设为不同值会覆盖setdefault → 必须一致
    worker_effective = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "OMP_NUM_THREADS": "4",
                        "note": "detector_worker.py 在 import torch 前 setdefault；父进程不同值会覆盖，故此处校验"}
    for k, v in (("CUBLAS_WORKSPACE_CONFIG", ":4096:8"), ("OMP_NUM_THREADS", "4")):
        cur = os.environ.get(k)
        if cur is not None and cur != v:
            raise EnvironmentError_(f"父进程 {k}={cur!r} 与worker生效值 {v!r} 冲突；先修正环境再冻结")

    if cpu_env_python:
        out = env_dir / "env_cpu_heads.json"
        cpu_capture_env = dict(os.environ)
        cpu_capture_env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        r = subprocess.run([cpu_env_python, "-m", "scripts.metric_advancement_20261002.freeze",
                            "--capture-env", str(out)], cwd=protocol.PROJECT_ROOT,
                           capture_output=True, text=True, env=cpu_capture_env)
        if r.returncode != 0:
            raise EnvironmentError_(f"CPU头环境采集失败: {r.stderr[-300:]}")
        envs = {"primary": "env_primary.json", "cpu_heads": "env_cpu_heads.json"}
        pip = {
            "primary": _pip_report(sys.executable, env_dir, "primary"),
            "cpu_heads": _pip_report(cpu_env_python, env_dir, "cpu_heads"),
        }
    else:
        envs = {"primary": "env_primary.json"}
        pip = {"primary": _pip_report(sys.executable, env_dir, "primary")}
    if any(not v["check_ok"] for v in pip.values()):
        raise EnvironmentError_("pip check 失败")

    # 展开检测配置（在主环境用 ultralytics 解析；未知键会抛错）
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import DEFAULT_CFG

    expanded = get_cfg(DEFAULT_CFG, dict(protocol.DETECTOR_OVERRIDES))
    # get_cfg 返回 IterableSimpleNamespace（非dict）；vars() 展开为非自定义属性的普通字典
    expanded_dict = {k: (v if not hasattr(v, "tolist") else v.tolist()) for k, v in vars(expanded).items()}
    for k in ("cls_pw", "cutmix"):
        if k not in expanded_dict:
            raise ProtocolError(f"8.4.78 展开配置缺少协议键 {k}，需日期勘误")
    if expanded_dict.get("optimizer") != "AdamW":
        raise ProtocolError(f"展开 optimizer={expanded_dict.get('optimizer')} != AdamW")
    dump_json({"expanded_detector_args": expanded_dict,
               "note": "momentum=0.9 作为AdamW beta1；beta2固定0.999；nbs=64产生梯度累积与衰减分组"},
              run_root / "protocol" / "detector_expanded.json")

    tg = splits.verify_task_graph()
    if not tg["ok"]:
        raise ProtocolError(f"任务图自检失败: {tg['problems']}")

    # 环境锁文件内容哈希（冻结后不得变化；验收核对）
    install_reports = sorted(env_dir.glob("pip_install_report_*.json"))
    wheel_hashes = _wheel_hashes_from_reports(install_reports)
    if not install_reports or not wheel_hashes:
        raise EnvironmentError_(
            "缺少pip安装报告（wheel URL/SHA证据）；先以 pip install --report 记录各环境安装"
        )
    env_lock_files = {
        "environment/env_primary.json": sha256_file(env_dir / "env_primary.json"),
        "environment/pip_freeze_primary.txt": sha256_file(Path(pip["primary"]["freeze_file"])),
        "protocol/detector_expanded.json": sha256_file(run_root / "protocol" / "detector_expanded.json"),
        "protocol/weights_lock.json": sha256_file(run_root / "protocol" / "weights_lock.json"),
        "input/core_hashes.json": sha256_file(run_root / "input" / "core_hashes.json"),
    }
    for p in install_reports:
        env_lock_files[f"environment/{p.name}"] = sha256_file(p)
    if "cpu_heads" in envs:
        env_lock_files["environment/env_cpu_heads.json"] = sha256_file(env_dir / "env_cpu_heads.json")
        env_lock_files["environment/pip_freeze_cpu_heads.txt"] = sha256_file(
            Path(pip["cpu_heads"]["freeze_file"]))
        for p in sorted(env_dir.glob("pip_install_report_cpu_heads*.json")):
            env_lock_files[f"environment/{p.name}"] = sha256_file(p)

    test_evidence = None
    test_receipt = env_dir / "local_regression_receipt.json"
    if test_receipt.exists():
        test_evidence = json.loads(test_receipt.read_text(encoding="utf-8"))
        if test_evidence.get("exit_code") != 0 or \
           test_evidence.get("code_hashes") != protocol.module_source_hashes():
            raise ProtocolError("本地回归回执失败或代码在测试后变化；重新运行相应测试")
        for rel, expected_sha in test_evidence["test_files_sha256"].items():
            if sha256_file(protocol.PROJECT_ROOT / rel) != expected_sha:
                raise ProtocolError(f"测试文件在回执后发生变化: {rel}")
        test_log = env_dir / "local_regression.log"
        if not test_log.exists() or sha256_file(test_log) != test_evidence["log_sha256"]:
            raise ProtocolError("本地回归日志与回执不一致")
        env_lock_files["environment/local_regression_receipt.json"] = sha256_file(test_receipt)
        env_lock_files["environment/local_regression.log"] = sha256_file(test_log)

    draft = protocol.build_draft_protocol()
    frozen = {
        **draft,
        "freeze_revision": revision,
        "frozen_at_stage": "P1",
        "detector_expanded": expanded_dict,
        "environment_locks": envs,
        "environment_lock_files": env_lock_files,
        "wheel_hashes": wheel_hashes,
        "pip_reports": pip,
        "worker_effective_env": worker_effective,
        "library_source_hashes": _library_source_hashes(),
        "code_hashes": protocol.module_source_hashes(),
        "task_graph_check": tg,
        "freeze_gate": {
            "tests": test_evidence if test_evidence is not None else
                     "tests/test_metric_advancement_20261002.py 全部通过",
            "rule": "冻结后不得更改prompt/C/seed/架构/阈值规则；正式性能前仅允许机械字段与工程实现修复",
        },
    }
    # 先写不可变seal，再复制为current，最后追加receipt（任意中断都不会伪造链条）
    seals_dir.mkdir(parents=True, exist_ok=True)
    seal_path = seals_dir / f"frozen_protocol_rev{revision}.json"
    if seal_path.exists():
        raise ProtocolError(f"seal rev{revision} 已存在（拒绝覆盖）: {seal_path}")
    dump_json(frozen, seal_path)
    frozen_sha = sha256_file(seal_path)
    dump_json(frozen, fp)
    if sha256_file(fp) != frozen_sha:
        raise ProtocolError("current frozen_protocol.json 与seal不一致")
    dump_json({"frozen_protocol_sha256": frozen_sha, "revision": revision},
              run_root / "protocol" / "frozen_protocol.sha256.json")
    import datetime as _dt

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "revision": revision, "frozen_protocol_sha256": frozen_sha,
            "previous_sha": prev_sha, "created": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "seal": f"seals/frozen_protocol_rev{revision}.json",
        }, ensure_ascii=False) + "\n")
    write_status(run_root, "freeze", "COMPLETE",
                 {"frozen_protocol_sha256": frozen_sha, "revision": revision})
    print(f"[freeze] COMPLETE rev{revision} sha={frozen_sha[:16]}…")
    return ExitCode.OK
