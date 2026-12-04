"""阶段 CLI（交接版第4节命令合同）。

不得在 import 或 prepare 时启动训练。所有阶段显式接收 --run-root。
退出码合同见 protocol.ExitCode。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys
import traceback
from pathlib import Path

from . import protocol as P
from .protocol import ExitCode, ProtocolError, write_status

_EXIT_BY_ERROR = {
    P.ProtocolError: ExitCode.PROTOCOL,
    P.EnvironmentError_: ExitCode.ENVIRONMENT,
    P.NonFiniteError: ExitCode.NON_FINITE,
    P.OomError: ExitCode.OOM,
    P.StageDependencyError: ExitCode.STAGE_DEPENDENCY,
    P.AcceptanceError: ExitCode.ACCEPTANCE,
    P.NonConvergenceError: ExitCode.NON_CONVERGENCE,
    P.PaidAuthorizationError: ExitCode.PAID_AUTHORIZATION,
}


def _exit_for(exc: BaseException) -> int:
    for etype, code in _EXIT_BY_ERROR.items():
        if isinstance(exc, etype):
            return code
    if isinstance(exc, (KeyboardInterrupt, SystemExit)):
        raise exc
    return ExitCode.PROTOCOL


def _default_run_root() -> Path:
    stamp = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(f"F:/AI/fire_project/runs/metric_advancement_{stamp}")


def cmd_prepare(args) -> int:
    from . import prepare

    run_root = Path(args.run_root) if args.run_root else _default_run_root()
    created = P.ensure_run_root(run_root)
    print(f"[prepare] 运行目录: {created}")
    audit = prepare.run_prepare(
        created,
        dataset_root=Path(args.dataset_root) if args.dataset_root else None,
        project_root=Path(args.project_root) if args.project_root else None,
    )
    write_status(created, "prepare", P.STATUS_COMPLETE, {
        "n_images_audited": audit.get("n_images_audited"),
        "data_audit": "input/data_audit.json",
    })
    print("[prepare] COMPLETE")
    return ExitCode.OK


def cmd_verify(args) -> int:
    from . import prepare

    run_root = P.require_run_root(args.run_root)
    st = P.read_status(run_root, "prepare")
    if not st or st.get("status") not in (P.STATUS_COMPLETE, P.STATUS_REUSED):
        raise P.StageDependencyError("verify 依赖 prepare 完成")
    # verify = 重跑审计的只读复核（哈希/映射/派生标签），不重复生成
    result = prepare.verify_prepared(run_root)
    write_status(run_root, "verify", P.STATUS_COMPLETE, result)
    print("[verify] COMPLETE")
    return ExitCode.OK


def cmd_smoke(args) -> int:
    from . import smoke

    run_root = P.require_run_root(args.run_root)
    return smoke.run_smoke(run_root, engineering_only=args.engineering_only)


def cmd_lock_weights(args) -> int:
    from . import freeze as freeze_mod

    run_root = P.require_run_root(args.run_root)
    return freeze_mod.run_lock_weights(
        run_root, siglip_dir=args.siglip_dir, yolo_dir=args.yolo_dir
    )


def cmd_freeze(args) -> int:
    from . import freeze as freeze_mod

    if getattr(args, "capture_env", None):
        return freeze_mod.cmd_capture_env(args)
    run_root = P.require_run_root(args.run_root)
    return freeze_mod.run_freeze(run_root, cpu_env_python=args.cpu_env,
                                 revise=bool(getattr(args, "revise", False)))


def cmd_extract_semantic(args) -> int:
    from . import semantic

    run_root = P.require_run_root(args.run_root)
    semantic.extract_run(run_root)  # 返回结果为内部信息；CLI 契约只认退出码
    return ExitCode.OK


def cmd_fit_heads(args) -> int:
    from . import heads

    run_root = P.require_run_root(args.run_root)
    return heads.run_fit_heads(run_root)


def cmd_train_detectors(args) -> int:
    from . import detector_train

    run_root = P.require_run_root(args.run_root)
    return detector_train.run_train_detectors(run_root, only=args.only, dry_run=args.dry_run)


def cmd_select(args) -> int:
    from . import selection

    run_root = P.require_run_root(args.run_root)
    return selection.run_select(run_root)


def cmd_evaluate(args) -> int:
    from . import selection

    run_root = P.require_run_root(args.run_root)
    return selection.run_evaluate(run_root)


def cmd_accept(args) -> int:
    from . import acceptance

    run_root = P.require_run_root(args.run_root)
    return acceptance.run_accept(run_root)


def cmd_fit_final(args) -> int:
    from . import export

    run_root = P.require_run_root(args.run_root)
    return export.run_fit_final(run_root)


def cmd_predict(args) -> int:
    from . import predict

    return predict.run_predict(
        images=Path(args.images),
        package=Path(args.model_package),
        output_dir=Path(args.output_dir),
        siglip_dir=getattr(args, "siglip_dir", None),
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m scripts.metric_advancement_20261002.runner")
    sub = ap.add_subparsers(dest="stage", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--run-root", default=None)
    p.add_argument("--dataset-root", default=None, help="显式数据根（默认项目根）")
    p.add_argument("--project-root", default=None)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("verify")
    p.add_argument("--run-root", required=True)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("smoke")
    p.add_argument("--run-root", required=True)
    p.add_argument("--engineering-only", action="store_true")
    p.set_defaults(func=cmd_smoke)

    p = sub.add_parser("lock-weights")
    p.add_argument("--run-root", required=True)
    p.add_argument("--siglip-dir", default=None)
    p.add_argument("--yolo-dir", default=None)
    p.set_defaults(func=cmd_lock_weights)

    p = sub.add_parser("freeze")
    p.add_argument("--run-root", required=True)
    p.add_argument("--cpu-env", default=None, help="CPU头环境解释器路径（可选，采集第二环境锁）")
    p.add_argument("--revise", action="store_true", help="显式允许在已有冻结上追加修订seal（拒绝静默覆盖）")
    p.add_argument("--capture-env", default=None, help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_freeze)

    p = sub.add_parser("extract-semantic")
    p.add_argument("--run-root", required=True)
    p.set_defaults(func=cmd_extract_semantic)

    p = sub.add_parser("fit-heads")
    p.add_argument("--run-root", required=True)
    p.set_defaults(func=cmd_fit_heads)

    p = sub.add_parser("train-detectors")
    p.add_argument("--run-root", required=True)
    p.add_argument("--only", default=None, help="仅运行指定任务ID（逗号分隔；仅供恢复）")
    p.add_argument("--dry-run", action="store_true", help="只列出任务图，不训练")
    p.set_defaults(func=cmd_train_detectors)

    p = sub.add_parser("select")
    p.add_argument("--run-root", required=True)
    p.set_defaults(func=cmd_select)

    p = sub.add_parser("evaluate")
    p.add_argument("--run-root", required=True)
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("accept")
    p.add_argument("--run-root", required=True)
    p.set_defaults(func=cmd_accept)

    p = sub.add_parser("fit-final")
    p.add_argument("--run-root", required=True)
    p.set_defaults(func=cmd_fit_final)

    p = sub.add_parser("predict")
    p.add_argument("--images", required=True)
    p.add_argument("--model-package", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--siglip-dir", default=None,
                   help="SigLIP权重目录重映射（跨机/Linux）；仍按包内逐文件SHA256核验")
    p.set_defaults(func=cmd_predict)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:  # noqa: BLE001 — 顶层映射退出码
        code = _exit_for(exc)
        print(f"[runner] 阶段失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc()
        print(f"[runner] 退出码: {code}")
        return code


if __name__ == "__main__":
    raise SystemExit(main())
