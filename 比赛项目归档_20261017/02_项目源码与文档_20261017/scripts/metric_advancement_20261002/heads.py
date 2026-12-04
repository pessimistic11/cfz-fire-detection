"""P2 分类头拟合（交接版第7.3节）。

StandardScaler 与逻辑回归只拟合相应训练成员，输入 float64。
LogisticRegression: l2, C=1.0, lbfgs, max_iter=5000, tol=1e-6, 有截距, 无类别加权。
收敛警告视为失败（退出码26）。独立数值复算 sigmoid(((X-mean)/scale)@coef+intercept)
与保存分数绝对差 ≤1e-12。单类训练成员停止。
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import warnings
from pathlib import Path

import numpy as np

from . import protocol, semantic, splits
from .protocol import NonConvergenceError, NonFiniteError, ProtocolError, dump_json

_LR_KW = protocol.HEAD_CONFIG["logistic_regression"]


def _load_labels(run_root: Path) -> dict[str, int]:
    audit = protocol.load_json(run_root / "input" / "data_audit.json")
    if audit.get("status") != "OK":
        raise ProtocolError("data_audit 状态不是 OK，禁止拟合")
    mapping = protocol.load_json(run_root / "input" / "input_mapping.json")
    # 标签从官方labels json按映射顺序读取（prepare 已校验一致性）
    resolved = protocol.load_json(run_root / "input" / "resolved_paths.json")
    labels = protocol.load_json_strict(Path(resolved["labels_json_resolved"]))
    return {fn: int(labels[fn]) for fn in mapping["file_name"]}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def run_fit_heads(run_root: Path) -> int:
    run_root = Path(run_root)
    protocol.require_stage(run_root, "freeze")
    protocol.require_stage(run_root, "extract-semantic")
    frozen_sha = protocol.sha256_file(run_root / "protocol" / "frozen_protocol.json")

    labels = _load_labels(run_root)
    names = list(labels.keys())
    csv_rows = list(csv.DictReader(open(protocol.PROJECT_ROOT / protocol.SOURCE_CSV, encoding="utf-8")))
    fold_of = {r["file_name"]: int(r["fold"]) for r in csv_rows}
    if set(fold_of) != set(names):
        raise ProtocolError("来源CSV与输入映射文件名不一致")

    feats = semantic.build_branch_features(run_root)

    graph = splits.semantic_task_graph()
    heads_dir = run_root / "heads"
    summary = {"fits": [], "n_total": 0, "frozen_protocol_sha256": frozen_sha}
    for fit in graph["fits"]:
        branch = fit["branch"]
        X = feats[branch].astype(np.float64)
        out_dir = heads_dir / branch
        out_dir.mkdir(parents=True, exist_ok=True)

        member_sources = fit["member_sources"]
        train_idx = [i for i, n in enumerate(names) if fold_of[n] in member_sources]
        score_idx = [i for i, n in enumerate(names) if fold_of[n] == fit["score_fold"]]
        Xtr, ytr = X[train_idx], np.array([labels[names[i]] for i in train_idx], dtype=np.int64)
        if len(set(ytr.tolist())) != 2:
            raise ProtocolError(f"{fit['fit_id']} 训练成员单类，查成员错误")
        if not np.all(np.isfinite(Xtr)):
            raise NonFiniteError(f"{fit['fit_id']} 特征非有限")

        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            try:
                Ztr = scaler.fit_transform(Xtr)
            except ConvergenceWarning as w:
                raise NonConvergenceError(f"{fit['fit_id']} scaler 警告: {w}") from w
            clf = LogisticRegression(
                penalty=_LR_KW["penalty"], C=_LR_KW["C"], solver=_LR_KW["solver"],
                max_iter=_LR_KW["max_iter"], tol=_LR_KW["tol"],
                fit_intercept=_LR_KW["fit_intercept"], class_weight=_LR_KW["class_weight"],
                dual=_LR_KW["dual"],
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    clf.fit(Ztr, ytr)
            except ConvergenceWarning as w:
                raise NonConvergenceError(f"{fit['fit_id']} 逻辑回归未收敛: {w}") from w

        if list(clf.classes_) != [0, 1]:
            raise ProtocolError(f"{fit['fit_id']} classes 不是[0,1]")

        Xsc = X[score_idx]
        Zsc = (Xsc - scaler.mean_) / scaler.scale_
        scores = clf.predict_proba(Zsc)[:, 1].astype(np.float64)

        # 独立数值复算
        manual = _sigmoid(Zsc @ clf.coef_[0] + clf.intercept_[0])
        max_diff = float(np.max(np.abs(manual - scores)))
        if max_diff > 1e-12:
            dump_json({"fit_id": fit["fit_id"], "max_diff": max_diff}, out_dir / "numeric_fail.json")
            raise ProtocolError(f"{fit['fit_id']} 数值复算差 {max_diff:.3e} > 1e-12")
        if not np.all(np.isfinite(scores)):
            raise NonFiniteError(f"{fit['fit_id']} 分数非有限")

        rec = {
            "fit_id": fit["fit_id"],
            "branch": branch,
            "kind": fit["kind"],
            "outer": fit["outer"],
            "inner": fit["inner"],
            "member_sources": member_sources,
            "score_fold": fit["score_fold"],
            "n_train": len(train_idx),
            "n_score": len(score_idx),
            "scaler": {"mean": scaler.mean_.tolist(), "var": scaler.var_.tolist(),
                       "scale": scaler.scale_.tolist(), "n_features_in": int(scaler.n_features_in_)},
            "coef": clf.coef_.tolist(),
            "intercept": clf.intercept_.tolist(),
            "classes": clf.classes_.tolist(),
            "n_iter": int(clf.n_iter_[0]) if hasattr(clf.n_iter_, "__len__") else int(clf.n_iter_),
            "train_members": [names[i] for i in train_idx],
            "score_members": [names[i] for i in score_idx],
            "numeric_recompute_max_abs_diff": max_diff,
            "frozen_protocol_sha256": frozen_sha,
        }
        dump_json(rec, out_dir / f"{fit['fit_id']}.json")
        np.save(out_dir / f"{fit['fit_id']}_scores.npy",
                np.array([[names[i], scores[k]] for k, i in enumerate(score_idx)], dtype=object),
                allow_pickle=True)
        summary["fits"].append({"fit_id": fit["fit_id"], "n_train": len(train_idx),
                                "n_score": len(score_idx), "n_iter": rec["n_iter"],
                                "max_diff": max_diff})
        summary["n_total"] += 1
        if summary["n_total"] % 10 == 0:
            print(f"[fit-heads] {summary['n_total']}/50")

    if summary["n_total"] != 50:
        raise ProtocolError(f"头拟合总数不是50: {summary['n_total']}")
    dump_json(summary, heads_dir / "heads_summary.json")
    dump_json({"status": "COMPLETE", "n_fits": summary["n_total"]},
              run_root / "status" / "fit-heads.json")
    print("[fit-heads] COMPLETE 50次拟合")
    return 0
