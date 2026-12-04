"""P6 条件全量选择、拟合与导出（交接版第12节）。

仅当 accept 后裁决 QUALIFIED_FOR_FINAL_FIT 才执行。
- 用四分支各自五来源Eo OOF在全部1100训练侧重复同一阈值规则，选一个生产分支。
- S8/S16胜出：全1100拟合一个scaler+头；YN/YS胜出：全1100三seed正式训练（同环境50 epochs）。
- 标签一律按 input_mapping.file_name 顺序对齐（R3）；包内资产用相对路径+逐文件SHA256。
- PROMOTABLE 需离线（HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE）运行8图工程验收并输出合法官方JSON；
  这是工程验收，非质量/泛化证据。
- 不全量训练全部分支；不拿外层最好checkpoint或旧N3权重当生产模型。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import protocol, selection
from .protocol import (
    ExitCode,
    ProtocolError,
    StageDependencyError,
    dump_json,
    sha256_file,
    write_status,
)

PACKAGE_FORMAT_VERSION = 2


def _five_source_oof(run_root: Path, branch: str) -> tuple[list[str], np.ndarray, list[int]]:
    """分支的五来源Eo OOF：外层o的Eo分数即 fold o 的OOF。"""
    names, scores, labels = [], [], []
    resolved = protocol.load_json(run_root / "input" / "resolved_paths.json")
    all_labels = {k: int(v) for k, v in json.loads(
        Path(resolved["labels_json_resolved"]).read_text(encoding="utf-8")).items()}
    for o in range(5):
        sc = selection._branch_outer_scores(run_root, branch, o)
        for fn, s in sc.items():
            names.append(fn)
            scores.append(float(s))
            labels.append(all_labels[fn])
    if len(names) != 1100 or len(set(names)) != 1100:
        raise ProtocolError(f"{branch} 五来源OOF覆盖错误: {len(names)}")
    return names, np.array(scores, dtype=np.float64), labels


def _select_production(run_root: Path) -> dict:
    branch_res = {}
    for branch in ("S8", "S16", "YN", "YS"):
        names, scores, labels = _five_source_oof(run_root, branch)
        from . import threshold as _thr  # 全训练侧校准复用同一唯一规则（非新泛化成绩）

        sel = _thr.select_threshold(scores.tolist(), labels)
        branch_res[branch] = {
            "threshold": sel["threshold"], "confusion": sel["confusion"],
            "f1": 2 * sel["confusion"]["tp"] / (2 * sel["confusion"]["tp"] + sel["confusion"]["fp"] + sel["confusion"]["fn"]),
            "recall": sel["confusion"]["tp"] / (sel["confusion"]["tp"] + sel["confusion"]["fn"]),
            "note": "全训练侧校准/选择；不计作泛化成绩",
        }
    best = None
    for b in ("YN", "YS", "S8", "S16"):
        if best is None:
            best = b
            continue
        from . import metrics as _m

        cf = _m.compare_f1_int(branch_res[b]["confusion"], branch_res[best]["confusion"])
        if cf == 1 or (cf == 0 and _m.compare_recall_int(branch_res[b]["confusion"], branch_res[best]["confusion"]) == 1):
            best = b
    return {"branches": branch_res, "production_branch": best,
            "threshold": branch_res[best]["threshold"]}


def _labels_aligned(run_root: Path, names: list[str]) -> np.ndarray:
    """R3：标签按 file_name 逐一取值（禁止依赖JSON键序）。"""
    resolved = protocol.load_json(run_root / "input" / "resolved_paths.json")
    raw = json.loads(Path(resolved["labels_json_resolved"]).read_text(encoding="utf-8"))
    labels = {k: int(v) for k, v in raw.items()}
    missing = [n for n in names if n not in labels]
    if missing:
        raise ProtocolError(f"标签缺失 {len(missing)} 项: {missing[:5]}")
    y = np.array([labels[n] for n in names], dtype=np.int64)
    if set(y.tolist()) != {0, 1}:
        raise ProtocolError("全量训练侧标签不是双类")
    return y


def _offline_package_acceptance(run_root: Path, final_dir: Path, names: list[str]) -> dict:
    """PROMOTABLE 门：离线（禁网）子进程跑8图；校验scores有限+官方JSON契约。"""
    acc_dir = final_dir / "offline_acceptance"
    acc_dir.mkdir(parents=True, exist_ok=True)
    resolved = protocol.load_json(run_root / "input" / "resolved_paths.json")
    images_dir = Path(resolved["images_dir_resolved"])
    probe = names[:8]
    list_path = acc_dir / "input_list.txt"
    list_path.write_text("\n".join(str((images_dir / f).resolve()) for f in probe) + "\n",
                         encoding="utf-8")
    out_dir = acc_dir / "output"
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, "-m", "scripts.metric_advancement_20261002.runner", "predict",
           "--images", str(list_path), "--model-package", str(final_dir),
           "--output-dir", str(out_dir)]
    proc = subprocess.run(cmd, cwd=str(protocol.PROJECT_ROOT), env=env,
                          capture_output=True, text=True)
    (acc_dir / "predict.log").write_text(proc.stdout + "\n---STDERR---\n" + proc.stderr,
                                         encoding="utf-8")
    problems = []
    if proc.returncode != 0:
        problems.append(f"predict exit={proc.returncode}")
    if not (out_dir / "submission.json").exists():
        problems.append("submission.json缺失")
    if not (out_dir / "scores.jsonl").exists():
        problems.append("scores.jsonl缺失")
    if not problems:
        sub = json.loads((out_dir / "submission.json").read_text(encoding="utf-8"))
        if set(sub) != set(probe):
            problems.append(f"submission名单不符 {len(sub)}/{len(probe)}")
        elif any(v not in (0, 1) or isinstance(v, bool) for v in sub.values()):
            problems.append("submission含非整数0/1")
        thr = float(json.loads((final_dir / "candidate_manifest.json").read_text(encoding="utf-8"))["threshold"])
        lines = [json.loads(ln) for ln in (out_dir / "scores.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) != len(probe) or len({l["file_name"] for l in lines}) != len(probe):
            problems.append("scores行数/唯一性不符")
        elif not all(isinstance(l["score"], float) and np.isfinite(l["score"]) for l in lines):
            problems.append("scores含非有限")
        else:
            for l in lines:
                if l["final_label"] != (1 if float(l["score"]) >= thr else 0):
                    problems.append("final_label与阈值不一致")
                    break
    payload = {
        "status": "PROMOTABLE" if not problems else "NOT_PROMOTABLE",
        "problems": problems,
        "n_acceptance_images": len(probe),
        "offline_env": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        "note": "离线工程验收（无下载运行+官方JSON完整性）；非质量/泛化证据",
    }
    dump_json(payload, final_dir / "promotable.json")
    if problems:
        raise ProtocolError(f"PROMOTABLE 离线验收失败: {problems}")
    return payload


def run_fit_final(run_root: Path) -> int:
    run_root = Path(run_root)
    st = protocol.read_status(run_root, "accept")
    if not st or st.get("status") != "COMPLETE":
        raise StageDependencyError("fit-final 依赖 accept COMPLETE")
    verdict = protocol.load_json(run_root / "evaluation" / "verdict.json")
    if verdict["verdict"] != "QUALIFIED_FOR_FINAL_FIT":
        raise ProtocolError(f"裁决 {verdict['verdict']} 不允许最终拟合（不从消融最高分补晋级）")

    prod = _select_production(run_root)
    dump_json(prod, run_root / "protocol" / "production_selection.json")
    branch = prod["production_branch"]
    final_dir = run_root / "final"
    final_dir.mkdir(exist_ok=True)

    mapping = protocol.load_json(run_root / "input" / "input_mapping.json")
    names = mapping["file_name"]
    extraction_order = protocol.load_json(run_root / "semantic" / "extraction_meta.json")["file_order"]
    if extraction_order != names:
        raise ProtocolError("特征行序与 input_mapping.file_name 不一致，禁止对齐假设")
    lock = protocol.load_json(run_root / "protocol" / "weights_lock.json")

    package = {
        "package_format_version": PACKAGE_FORMAT_VERSION,
        "branch": branch,
        "threshold": repr(float(prod["threshold"])),
        "selection_basis": "全1100训练侧五来源Eo OOF，同一阈值规则；F1→Recall→YN→YS→S8→S16",
        "selection_detail": prod["branches"],
        "scope_claim": "来源隔离内部验证达门槛；全量校准不计泛化成绩；N3默认入口不变",
        "selection_evidence": {
            "verdict_sha256": sha256_file(run_root / "evaluation" / "verdict.json"),
            "acceptance_sha256": sha256_file(run_root / "acceptance" / "acceptance.json"),
        },
        "siglip_local_dir": lock["siglip"]["local_dir"],
        "siglip_local_dir_note": "构建机路径提示；目标机（含Linux）可用 predict --siglip-dir 重映射，逐文件SHA256不变",
        "siglip_model_sha256": lock["siglip"]["files"]["model.safetensors"]["sha256"],
        "siglip_files": {rel: {"sha256": meta["sha256"], "size": meta["size"]}
                         for rel, meta in sorted(lock["siglip"]["files"].items())},
        "assets": [],
        "run_root": str(run_root),
        "asset_path_rule": "包内资产为相对final/的路径，逐文件SHA256核验；外部权重目录另以sha256绑定",
    }

    if branch in ("S8", "S16"):
        from . import semantic as sem

        feats = sem.build_branch_features(run_root)
        X = feats[branch].astype(np.float64)
        y = _labels_aligned(run_root, names)
        if X.shape[0] != len(names):
            raise ProtocolError(f"特征行数 {X.shape[0]} != 名单 {len(names)}")
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        import warnings

        scaler = StandardScaler()
        Z = scaler.fit_transform(X)
        kw = protocol.HEAD_CONFIG["logistic_regression"]
        clf = LogisticRegression(penalty=kw["penalty"], C=kw["C"], solver=kw["solver"],
                                 max_iter=kw["max_iter"], tol=kw["tol"],
                                 fit_intercept=kw["fit_intercept"], class_weight=kw["class_weight"],
                                 dual=kw["dual"])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            clf.fit(Z, y)
        head_file = final_dir / f"head_{branch}.json"
        dump_json({
            "branch": branch, "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
            "coef": clf.coef_.tolist(), "intercept": clf.intercept_.tolist(),
            "classes": clf.classes_.tolist(), "n_iter": int(np.ravel(clf.n_iter_)[0]),
            "prompts_sha256": [protocol.sha256_text(p) for p in protocol.PROMPTS],
            "siglip_revision": protocol.SIGLIP_REVISION,
            "train_members_n": len(names),
            "train_members_sha256_text": protocol.sha256_text("\n".join(names)),
        }, head_file)
        package.update({"model_kind": "classifier"})
        package["assets"].append({"role": "head", "path": head_file.name,
                                  "sha256": sha256_file(head_file)})
    else:
        # 三次额外正式训练（全1100，同一验收环境；走 detector_train 统一合同与seal）
        import shutil

        from . import detector_train as dt

        images_src = Path(protocol.load_json(run_root / "input" / "resolved_paths.json")["images_dir_resolved"])
        weights_dir = Path(lock["yolo_assets_dir"])
        base_dir = run_root / "final" / f"full_{branch}"
        pkg_weights_dir = final_dir / "weights"
        pkg_weights_dir.mkdir(exist_ok=True)
        for seed in protocol.SEEDS:
            task = {
                "task_id": f"FINAL_{branch}_seed{seed}",
                "arch": "yolo11n" if branch == "YN" else "yolo11s",
                "seed": seed,
                "excluded": [],
                "member_sources": [0, 1, 2, 3, 4],
                "expected_train_images": 1100,
            }
            seed_dir = base_dir / f"seed{seed}"
            ds_dir = seed_dir / "dataset"

            def _builder(rr, t, im, _ds=ds_dir):
                return dt.build_dataset_full(rr, t, im, _ds)

            status = dt._train_task(run_root, task, images_src, weights_dir,
                                    task_dir=seed_dir, dataset_builder=_builder)
            last_pt = seed_dir / "train" / "weights" / "last.pt"
            if not last_pt.exists():
                raise ProtocolError(f"最终训练 {task['task_id']} 无 last.pt（status={status}）")
            dst = pkg_weights_dir / f"{task['task_id']}.pt"
            shutil.copyfile(last_pt, dst)
            if sha256_file(dst) != sha256_file(last_pt):
                raise ProtocolError(f"最终权重拷贝核验失败: {dst}")
            package["assets"].append({
                "role": "detector_weights", "seed": seed,
                "path": str(dst.relative_to(final_dir)).replace("\\", "/"),
                "sha256": sha256_file(dst),
                "source_task_dir": str(seed_dir),
            })
        package["model_kind"] = "detector"

    manifest_path = final_dir / "candidate_manifest.json"
    dump_json(package, manifest_path)
    acceptance = _offline_package_acceptance(run_root, final_dir, names)
    write_status(run_root, "fit-final", "COMPLETE", {
        "branch": branch, "promotable": acceptance["status"],
        "n_assets": len(package["assets"]),
    })
    print(f"[fit-final] COMPLETE branch={branch} assets={len(package['assets'])} "
          f"promotable={acceptance['status']}")
    return ExitCode.OK
