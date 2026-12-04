"""P3 检测矩阵调度（交接版第8、9.2节）。

每架构 10×3 Dij + 5×3 Eo = 45 任务；两架构 90。
- 数据集目录仅新运行空间：images/labels 链接官方只读源；train.txt 在执行机生成绝对路径。
- 训练期 val 列表=训练成员（train.txt），不含任何排除来源。
- 完成seal（manifest+last.pt+成员哈希）核验通过才复用；失败现场不覆盖。
- 评分与训练分离：训练完成但评分失败可仅恢复评分。
- 有向角色评分：Dij 三seed服务 (o=i,inner=j)/(o=j,inner=i)；评分名单按角色取排除折。
"""

from __future__ import annotations

import hashlib
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import protocol, splits
from .protocol import (
    ExitCode,
    OomError,
    ProtocolError,
    StageDependencyError,
    dump_json,
    require_stage,
    write_status,
)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            c = f.read(1 << 20)
            if not c:
                break
            h.update(c)
    return h.hexdigest()


def _link_dir(target: Path, link: Path) -> None:
    if link.exists():
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(str(target), str(link))


def _weights_dir(run_root: Path) -> Path:
    return Path(protocol.load_json(run_root / "protocol" / "weights_lock.json")["yolo_assets_dir"])


def build_dataset(run_root: Path, task: dict, images_src: Path) -> dict:
    ds_dir = run_root / "tasks" / task["task_id"] / "dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    labels_src = run_root / "input" / "yolo_labels"
    _link_dir(images_src, ds_dir / "images")
    _link_dir(labels_src, ds_dir / "labels")

    input_mapping = protocol.load_json(run_root / "input" / "input_mapping.json")
    by_fold = input_mapping["by_fold"]
    member_files = [f for s in task["member_sources"] for f in by_fold[str(s)]]
    if len(member_files) != task["expected_train_images"]:
        raise ProtocolError(
            f"{task['task_id']} 成员数 {len(member_files)} != 期望 {task['expected_train_images']}"
        )
    member_files_sorted = sorted(member_files)
    train_txt = ds_dir / "train.txt"
    train_txt.write_text(
        "\n".join(str((ds_dir / "images" / f).as_posix()) for f in member_files_sorted) + "\n",
        encoding="utf-8",
    )
    data_yaml = ds_dir / "data.yaml"
    data_yaml.write_text(
        f"path: {ds_dir.as_posix()}\n"
        f"train: {train_txt.as_posix()}\n"
        f"val: {train_txt.as_posix()}\n"  # 训练期val=训练成员；不含排除来源
        "nc: 1\nnames:\n  0: fire\n",
        encoding="utf-8",
    )
    return {"ds_dir": ds_dir, "train_members": member_files_sorted}


def build_dataset_full(run_root: Path, task: dict, images_src: Path, ds_dir: Path) -> dict:
    """条件最终拟合用：全部1100图训练数据集（val=训练成员；仅晋级后调用）。

    返回结构与 build_dataset 一致（ds_dir + train_members），供 _train_task 统一消费。
    """
    ds_dir = Path(ds_dir)
    ds_dir.mkdir(parents=True, exist_ok=True)
    _link_dir(images_src, ds_dir / "images")
    _link_dir(run_root / "input" / "yolo_labels", ds_dir / "labels")
    input_mapping = protocol.load_json(run_root / "input" / "input_mapping.json")
    member_files = sorted(f for s in task["member_sources"] for f in input_mapping["by_fold"][str(s)])
    if len(member_files) != task["expected_train_images"]:
        raise ProtocolError(f"最终训练成员数 {len(member_files)} != {task['expected_train_images']}")
    (ds_dir / "train.txt").write_text(
        "\n".join(str((ds_dir / "images" / f).as_posix()) for f in member_files) + "\n", encoding="utf-8")
    (ds_dir / "data.yaml").write_text(
        f"path: {ds_dir.as_posix()}\n"
        f"train: {(ds_dir / 'train.txt').as_posix()}\n"
        f"val: {(ds_dir / 'train.txt').as_posix()}\n"
        "nc: 1\nnames:\n  0: fire\n",
        encoding="utf-8",
    )
    return {"ds_dir": ds_dir, "train_members": member_files}


def _score_members(run_root: Path, task: dict, role: dict) -> list[str]:
    """角色评分名单 = 该任务排除折中对应折的成员。"""
    input_mapping = protocol.load_json(run_root / "input" / "input_mapping.json")
    by_fold = input_mapping["by_fold"]
    excluded = task["excluded"]
    # 对 Dij 任务：D<ij> 排除 i,j；两角色 inner=i / inner=j。
    # 对 Eo：角色 outer=o 评分 fold o。
    fold = role["score_fold"]
    if fold not in excluded:
        raise ProtocolError(f"{task['task_id']} 角色评分折 {fold} 不在排除集合 {excluded}")
    return sorted(by_fold[str(fold)])


def _run_worker(spec: dict, mode: str, log_path: Path) -> int:
    spec_path = log_path.parent / f"spec_{mode}.json"
    dump_json(spec, spec_path)
    cmd = [sys.executable, "-m", "scripts.metric_advancement_20261002.detector_worker",
           "--spec", str(spec_path), "--mode", mode]
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=protocol.PROJECT_ROOT)
    return proc.returncode


def _norm_path(p) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


def _load_member_shas(run_root: Path, members: list[str]) -> dict[str, dict[str, str]]:
    """成员核验清单：图片SHA（prepare核验过来源CSV）+ 派生标签SHA。缺失即停止。"""
    img_sha = protocol.load_json(run_root / "input" / "members_sha256.json")
    lab_sha = protocol.load_json(run_root / "input" / "labels_sha256.json")
    out: dict[str, dict[str, str]] = {}
    missing = []
    for f in members:
        im = img_sha.get(f)
        lb = lab_sha.get(Path(f).stem + ".txt")
        if im is None or lb is None:
            missing.append(f)
            continue
        out[f] = {"image_sha256": im, "label_sha256": lb}
    if missing:
        raise ProtocolError(f"成员核验清单缺失 {len(missing)} 项（先完成prepare全量SHA）: {missing[:5]}")
    return out


def _train_task(run_root: Path, task: dict, images_src: Path, weights_dir: Path, *,
                task_dir: Path | None = None, dataset_builder=None,
                epochs: int | None = None, require_frozen: bool = True) -> str:
    """返回 COMPLETE 或 REUSED。失败抛对应异常。

    task_dir/dataset_builder/epochs 供条件最终拟合（FINAL_*）与正式路径冒烟复用同一合同与seal；
    require_frozen=False 仅供 freeze 之前的工程冒烟（此时无 frozen_protocol.json）。
    默认 tasks/<task_id> + build_dataset + 协议50 epochs。
    """
    if task_dir is None:
        task_dir = run_root / "tasks" / task["task_id"]
    task_dir = Path(task_dir)
    task_dir.mkdir(parents=True, exist_ok=True)
    builder = dataset_builder or build_dataset
    ds = builder(run_root, task, images_src)
    init_w = weights_dir / ("yolo11n.pt" if task["arch"] == "yolo11n" else "yolo11s.pt")
    lock = protocol.load_json(run_root / "protocol" / "weights_lock.json")
    init_sha = lock["yolo_assets"][init_w.name]["sha256"]
    frozen_path = run_root / "protocol" / "frozen_protocol.json"
    if frozen_path.exists():
        frozen_sha = _sha256_file(frozen_path)
    elif require_frozen:
        raise StageDependencyError("缺少 protocol/frozen_protocol.json（先freeze）")
    else:
        frozen_sha = None  # 工程冒烟（freeze前）；seal中显式为null

    import shutil

    manifest_path = task_dir / "train_manifest.json"
    completion_path = task_dir / "completion.json"
    expected_save_dir = task_dir / "train"   # save_dir合同：project=task_dir, name=train
    last_pt = expected_save_dir / "weights" / "last.pt"

    overrides = dict(protocol.DETECTOR_OVERRIDES)
    overrides.update({
        "model": str(init_w),
        "data": str(ds["ds_dir"] / "data.yaml"),
        "project": str(task_dir),          # save_dir合同：project=task_dir, name=train
        "name": "train",                   # → tasks/<task_id>/train/weights/last.pt
        "exist_ok": True,
        "seed": int(task["seed"]),
        "epochs": int(epochs if epochs is not None else protocol.DETECTOR_OVERRIDES["epochs"]),
    })

    member_table = _load_member_shas(run_root, ds["train_members"])
    train_txt = ds["ds_dir"] / "train.txt"
    train_txt_sha = _sha256_file(train_txt)

    if manifest_path.exists() and completion_path.exists() and last_pt.exists():
        comp = protocol.load_json(completion_path)
        if (comp.get("last_pt_sha256") == _sha256_file(last_pt)
                and comp.get("manifest_sha256") == _sha256_file(manifest_path)
                and comp.get("overrides") == overrides
                and comp.get("train_members") == ds["train_members"]
                and comp.get("train_txt_sha256") == train_txt_sha
                and comp.get("frozen_protocol_sha256") == frozen_sha
                and _norm_path(comp.get("expected_save_dir", "")) == _norm_path(expected_save_dir)):
            return "REUSED"
        raise ProtocolError(f"{task['task_id']} 存在完成记录但哈希核验失败；停止，不覆盖")

    # 失败/未完成现场：任何残留（train目录、manifest、失败记录、陈旧completion）都先归档
    scene_exists = any([
        (task_dir / "train").exists(),
        manifest_path.exists(),
        (task_dir / "train_failed.json").exists(),
        completion_path.exists(),
    ])
    if scene_exists:
        failed_dir = run_root / "failed_attempts" / task["task_id"]
        n = 1
        while (failed_dir / f"attempt{n}").exists():
            n += 1
        dest = failed_dir / f"attempt{n}"
        dest.mkdir(parents=True, exist_ok=True)
        if (task_dir / "train").exists():
            shutil.move(str(task_dir / "train"), str(dest / "train"))
        for f in ("train_manifest.json", "train_failed.json", "completion.json"):
            if (task_dir / f).exists():
                shutil.move(str(task_dir / f), str(dest / f))
        raise ProtocolError(
            f"{task['task_id']} 存在未完成/失败现场，已完整移至 failed_attempts/attempt{n} 并停止；"
            "请人工确认现场后重跑（新attempt不覆盖旧attempt）"
        )

    spec = {
        "task_id": task["task_id"],
        "arch": task["arch"],
        "seed": task["seed"],
        "initial_weights": str(init_w),
        "initial_weights_sha256": init_sha,
        "train_members_n": len(ds["train_members"]),
        "val_members_n": len(ds["train_members"]),
        "train_members": ds["train_members"],
        "members": member_table,
        "images_dir": str(images_src),
        "labels_dir": str(run_root / "input" / "yolo_labels"),
        "train_txt": str(train_txt),
        "train_txt_sha256": train_txt_sha,
        "frozen_protocol_sha256": frozen_sha,
        "expected_save_dir": str(expected_save_dir),
        "overrides": overrides,
        "run_dir": str(task_dir),
    }
    t0 = time.time()
    code = _run_worker(spec, "train", task_dir / "logs" / "train.log")
    if code != 0:
        fail_path = task_dir / "train_failed.json"
        if fail_path.exists():
            fail = protocol.load_json(fail_path)
            msg = fail.get("message", "")
            if "GPU_OOM_PROTOCOL_STOP" in msg or "out of memory" in msg.lower() or "显存" in msg:
                raise OomError(f"{task['task_id']} OOM: {msg[:200]}")
        raise ProtocolError(f"{task['task_id']} 训练失败 exit={code}，日志: {task_dir / 'logs' / 'train.log'}")
    if not manifest_path.exists() or not last_pt.exists():
        raise ProtocolError(f"{task['task_id']} 训练退出0但缺少manifest/last.pt")
    manifest = protocol.load_json(manifest_path)
    if _norm_path(manifest.get("save_dir", "")) != _norm_path(expected_save_dir):
        raise ProtocolError(f"{task['task_id']} save_dir 合同不符: {manifest.get('save_dir')}")

    completion = {
        "task_id": task["task_id"],
        "last_pt_sha256": _sha256_file(last_pt),
        "manifest_sha256": _sha256_file(manifest_path),
        "overrides": overrides,
        "train_members": ds["train_members"],
        "train_members_sha256": {f: v["image_sha256"] for f, v in member_table.items()},
        "members": member_table,
        "train_txt_sha256": train_txt_sha,
        "frozen_protocol_sha256": frozen_sha,
        "expected_save_dir": str(expected_save_dir),
        "initial_weights_sha256": init_sha,
        "wall_seconds": round(time.time() - t0, 3),
    }
    dump_json(completion, completion_path)
    return "COMPLETE"


def _score_task_role(run_root: Path, task: dict, role: dict, images_src: Path,
                     task_dir: Path | None = None) -> Path:
    """对 (task, role) 评分一次；输出 tasks/<task_id>/scores/<role_id>.csv + .meta.json。

    task_dir 覆盖仅供 R1 正式路径冒烟的夹具目录（environment/formal_path_smoke/<branch>，
    不进入90任务矩阵）；默认严格按 tasks/<task_id>。
    缓存复用必须同时满足：CSV存在、meta存在、meta引用的last.pt sha与完成seal一致、
    CSV逐字节SHA一致、名单精确等于角色评分折成员、分数全有限。否则停止，不覆盖。
    """
    import math

    task_dir = Path(task_dir) if task_dir is not None else run_root / "tasks" / task["task_id"]
    last_pt = task_dir / "train" / "weights" / "last.pt"
    comp = protocol.load_json(task_dir / "completion.json")
    last_pt_sha = _sha256_file(last_pt)
    if last_pt_sha != comp["last_pt_sha256"]:
        raise ProtocolError(f"{task['task_id']} last.pt 哈希与完成seal不一致，拒绝评分")

    role_id = role["role_id"]
    out_csv = task_dir / "scores" / f"{role_id}.csv"
    meta_path = task_dir / "scores" / f"{role_id}.meta.json"
    score_files = _score_members(run_root, task, role)
    if out_csv.exists():
        if not meta_path.exists():
            raise ProtocolError(f"{task['task_id']}/{role_id} 评分缓存缺少meta；停止，不覆盖")
        meta = protocol.load_json(meta_path)
        problems = []
        if meta.get("csv_sha256") != _sha256_file(out_csv):
            problems.append("csv_sha")
        if meta.get("last_pt_sha256") != last_pt_sha:
            problems.append("last_pt_sha")
        if meta.get("score_files") != score_files:
            problems.append("score_files")
        if meta.get("inference") != dict(protocol.DETECTOR_INFERENCE):
            problems.append("inference")
        if problems:
            raise ProtocolError(f"{task['task_id']}/{role_id} 评分缓存核验失败 {problems}；停止，不覆盖")
        rows = list(csv.reader(open(out_csv, encoding="utf-8")))[1:]
        names = [r[0] for r in rows]
        if names != score_files or len(set(names)) != len(names):
            raise ProtocolError(f"{task['task_id']}/{role_id} 评分缓存名单不符或重复")
        vals = [float(r[1]) for r in rows]
        if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals):
            raise ProtocolError(f"{task['task_id']}/{role_id} 评分缓存含非有限/越界分数")
        return out_csv

    images_dir = protocol.load_json(run_root / "input" / "resolved_paths.json")["images_dir_resolved"]
    spec = {
        "task_id": f"{task['task_id']}:{role_id}",
        "last_pt": str(last_pt),
        "score_images": [str((Path(images_dir) / f).resolve()) for f in score_files],
        "inference": dict(protocol.DETECTOR_INFERENCE),
        "run_dir": str(task_dir / "scores"),
        "device": 0,
    }
    (task_dir / "scores").mkdir(exist_ok=True)
    t0 = time.time()
    code = _run_worker(spec, "score", task_dir / "scores" / f"score_{role_id}.log")
    if code != 0:
        raise ProtocolError(f"{task['task_id']}/{role_id} 评分失败 exit={code}")
    raw = task_dir / "scores" / "scores_raw.csv"
    if not raw.exists():
        raise ProtocolError(f"{task['task_id']}/{role_id} 评分退出0但无scores_raw.csv")
    rows = list(csv.reader(open(raw, encoding="utf-8")))[1:]
    names = [r[0] for r in rows]
    if names != score_files or len(set(names)) != len(names):
        raise ProtocolError(f"{task['task_id']}/{role_id} 评分名单不符或重复: {len(names)}/{len(score_files)}")
    vals = [float(r[1]) for r in rows]
    if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals):
        raise ProtocolError(f"{task['task_id']}/{role_id} 评分含非有限/越界分数")
    raw.replace(out_csv)
    dump_json({
        "task_id": task["task_id"], "role_id": role_id, "score_fold": role["score_fold"],
        "score_files": score_files, "csv_sha256": _sha256_file(out_csv),
        "last_pt_sha256": last_pt_sha, "inference": dict(protocol.DETECTOR_INFERENCE),
        "wall_seconds": round(time.time() - t0, 3),
    }, meta_path)
    return out_csv


def run_train_detectors(run_root: Path, *, only: str | None = None, dry_run: bool = False) -> int:
    run_root = Path(run_root)
    require_stage(run_root, "freeze")
    lock_path = run_root / "protocol" / "weights_lock.json"
    if not lock_path.exists():
        raise StageDependencyError("缺少 weights_lock.json")

    resolved = protocol.load_json(run_root / "input" / "resolved_paths.json")
    images_src = Path(resolved["images_dir_resolved"])
    weights_dir = _weights_dir(run_root)

    plan = {"archs": {}, "total": 0}
    for arch, branch in (("yolo11n", "YN"), ("yolo11s", "YS")):
        graph = splits.detector_task_graph(arch)
        tasks = graph["tasks"]
        if only:
            want = set(only.split(","))
            tasks = [t for t in tasks if t["task_id"] in want]
            if not tasks:
                raise ProtocolError(f"--only 未匹配任务: {only}")
        if dry_run:
            plan["archs"][branch] = [{"task_id": t["task_id"], "n": t["expected_train_images"],
                                      "excluded": t["excluded"], "seed": t["seed"]} for t in tasks]
            plan["total"] += len(tasks)
            continue
        results = {}
        for t in tasks:
            st = _train_task(run_root, t, images_src, weights_dir)
            results[t["task_id"]] = st
            print(f"[train-detectors] {t['task_id']}: {st}")
        plan["archs"][branch] = results
        plan["total"] += len(results)

    if dry_run:
        dump_json(plan, run_root / "tasks" / "dry_run_plan.json")
        print(f"[train-detectors] DRY_RUN 共{plan['total']}任务")
        return ExitCode.OK

    # 全部训练完成后：每个有向角色评分并做三seed float64均值
    _aggregate_all_roles(run_root, images_src, weights_dir)

    n_scored = len(list((run_root / "tasks" / "scores").glob("*.csv")))
    expected_roles = 2 * (20 + 5)  # 每分支 20 内层角色 + 5 外层角色
    if n_scored != expected_roles:
        raise ProtocolError(f"角色评分文件数 {n_scored} != 期望 {expected_roles}")

    write_status(run_root, "train-detectors", "COMPLETE", {"scored_roles": n_scored})
    return ExitCode.OK


def _aggregate_all_roles(run_root: Path, images_src: Path, weights_dir: Path) -> None:
    """每个有向角色：3个seed任务分别评分→float64均值→tasks/scores/<branch>_<role_id>.csv。"""
    out_dir = run_root / "tasks" / "scores"
    out_dir.mkdir(exist_ok=True)
    for arch, branch in (("yolo11n", "YN"), ("yolo11s", "YS")):
        # Dij：10个双排除任务，每个服务两个有向内层角色
        for t in splits.dij_tasks():
            i, j = t["excluded"]
            seed_tasks = []
            for seed in protocol.SEEDS:
                task = {
                    "task_id": f"{branch}_D{t['task_id'].replace('D','')}_seed{seed}",
                    "arch": arch, "seed": seed, "excluded": t["excluded"],
                    "member_sources": t["member_sources"],
                    "expected_train_images": t["expected_train_images"],
                }
                seed_tasks.append(task)
            for outer_o, inner_i in ((i, j), (j, i)):
                role_id = f"inner_o{outer_o}_i{inner_i}"
                _aggregate_role(run_root, seed_tasks, {"role_id": role_id, "score_fold": inner_i},
                                images_src, out_dir / f"{branch}_{role_id}.csv")
        # Eo
        for t in splits.eo_tasks():
            seed_tasks = []
            for seed in protocol.SEEDS:
                task = {
                    "task_id": f"{branch}_E{t['task_id'].replace('E','')}_seed{seed}",
                    "arch": arch, "seed": seed, "excluded": t["excluded"],
                    "member_sources": t["member_sources"],
                    "expected_train_images": t["expected_train_images"],
                }
                seed_tasks.append(task)
            role_id = f"outer_o{t['excluded'][0]}"
            _aggregate_role(run_root, seed_tasks, {"role_id": role_id, "score_fold": t["excluded"][0]},
                            images_src, out_dir / f"{branch}_{role_id}.csv")


def _aggregate_role(run_root: Path, seed_tasks: list[dict], role: dict, images_src: Path, out_csv: Path) -> None:
    import numpy as np

    per_seed = []
    seed_meta = []
    for task in seed_tasks:
        csv_path = _score_task_role(run_root, task, role, images_src)
        rows = list(csv.reader(open(csv_path, encoding="utf-8")))[1:]
        per_seed.append({r[0]: float(r[1]) for r in rows})
        seed_meta.append({"task_id": task["task_id"], "seed": task["seed"],
                          "csv_sha256": _sha256_file(csv_path)})
    files = sorted(per_seed[0].keys())
    for d in per_seed[1:]:
        if sorted(d.keys()) != files:
            raise ProtocolError(f"{role['role_id']} 各seed评分名单不一致")
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "score"])
        for fn in files:
            mean = sum(d[fn] for d in per_seed) / len(per_seed)  # float64 算术平均
            w.writerow([fn, repr(float(mean))])
    meta_path = out_csv.with_suffix(".meta.json")
    dump_json({
        "role_id": role["role_id"], "score_fold": role["score_fold"],
        "n_files": len(files), "seeds": seed_meta,
        "aggregation": "float64 mean of 3 seeds",
        "csv_sha256": _sha256_file(out_csv),
    }, meta_path)
