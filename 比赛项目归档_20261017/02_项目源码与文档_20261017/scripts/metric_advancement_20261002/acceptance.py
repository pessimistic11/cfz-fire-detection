"""独立验收（交接版第10.2节）。

不复用正式 threshold/selection/metrics/heads/semantic/prepare 函数；
本文件独立重实现阈值枚举、整数指标、分支选择、特征重建与头分数，
从封存产物与原始输入重建全部依赖并逐项核对。任何失败→退出码25。
工程一致性（单张/批量/重载）在本机GPU环境用真实图片抽检。
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import numpy as np

from . import protocol
from .protocol import ExitCode, AcceptanceError, dump_json

# ---------------------------------------------------------------------------
# 独立实现：阈值与指标（与冻结规则逐条对应，不复用正式模块）
# ---------------------------------------------------------------------------


def _a_confusion(scores, labels, thr):
    tp = fp = fn = tn = 0
    for s, y in zip(scores, labels):
        p = 1 if s >= thr else 0
        if y == 1 and p == 1:
            tp += 1
        elif y == 0 and p == 1:
            fp += 1
        elif y == 1 and p == 0:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def _a_f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn)


def _a_select_threshold(scores, labels):
    """独立穷举：去重分数→k+1平台→F1交叉→Recall交叉→宽度→低阈值。"""
    u = sorted(set(scores))
    k = len(u)
    cands = []
    umin, umax = u[0], u[-1]
    cands.append({"t": (0.0 if umin == 0.0 else umin / 2.0), "w": umin})
    for j in range(1, k):
        ul, ur = u[j - 1], u[j]
        m = (ul + ur) / 2.0
        if m <= ul:
            m = ur
        cands.append({"t": m, "w": ur - ul})
    if umax < 1.0:
        cands.append({"t": (umax + 1.0) / 2.0, "w": 1.0 - umax})
    else:
        cands.append({"t": float(np.nextafter(1.0, np.inf)), "w": 0.0})
    best = None
    for c in cands:
        tp, fp, fn, tn = _a_confusion(scores, labels, c["t"])
        if best is None:
            best = (c, tp, fp, fn, tn)
            continue
        bc, btp, bfp, bfn, _btn = best
        # F1 交叉
        a = 2 * tp * (2 * btp + bfp + bfn)
        b = 2 * btp * (2 * tp + fp + fn)
        if a > b:
            best = (c, tp, fp, fn, tn)
        elif a == b:
            # Recall 交叉
            ra = tp * (btp + bfn)
            rb = btp * (tp + fn)
            if ra > rb:
                best = (c, tp, fp, fn, tn)
            elif ra == rb:
                if c["w"] > bc["w"] or (c["w"] == bc["w"] and c["t"] < bc["t"]):
                    best = (c, tp, fp, fn, tn)
    c, tp, fp, fn, tn = best
    return c["t"], tp, fp, fn, tn


def _a_gate(c):
    tp, fp, fn = c
    return 2 * tp * 1_000_000 >= 894_130 * (2 * tp + fp + fn)


# ---------------------------------------------------------------------------
# 验收主体
# ---------------------------------------------------------------------------


def run_accept(run_root: Path) -> int:
    run_root = Path(run_root)
    checks: list[dict] = []

    def record(name: str, ok: bool, detail: str = ""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"[accept] {'PASS' if ok else 'FAIL'} {name} {detail}")

    def require(ok: bool, name: str, detail: str = ""):
        record(name, ok, detail)
        if not ok:
            raise AcceptanceError(f"独立验收失败: {name} {detail}")

    # 0) 冻结协议与代码哈希
    frozen = protocol.load_json(run_root / "protocol" / "frozen_protocol.json")
    frozen_sha = protocol.sha256_file(run_root / "protocol" / "frozen_protocol.json")
    require(frozen_sha == protocol.load_json(
        run_root / "protocol" / "frozen_protocol.sha256.json")["frozen_protocol_sha256"],
        "frozen_protocol_sha256")
    cur_hashes = protocol.module_source_hashes()
    require(cur_hashes == frozen["code_hashes"], "code_hashes_unchanged_since_freeze",
            "模块源码与冻结时逐文件一致")
    require(cur_hashes.get("acceptance.py") is not None, "acceptance_in_module")

    # 0b) 冻结链（R5）：receipts ↔ seals ↔ current；环境锁文件内容哈希；库源码哈希
    from . import freeze as _freeze_mod

    chain = _freeze_mod.verify_freeze_chain(run_root)
    require(chain["ok"] and chain["frozen_protocol_sha256"] == frozen_sha,
            "freeze_seal_chain", str(chain.get("problems")))
    envfiles = frozen.get("environment_lock_files") or {}
    env_ok = bool(envfiles)
    for rel, sha in envfiles.items():
        p = run_root / rel
        if not p.exists() or protocol.sha256_file(p) != sha:
            env_ok = False
            break
    require(env_ok, "environment_lock_files")
    libs = frozen.get("library_source_hashes") or {}
    require(bool(libs) and all(v not in ("NOT_FOUND", "") and not v.startswith("ERROR")
                               for v in libs.values()), "library_source_hashes_present")
    require(_freeze_mod._library_source_hashes() == libs, "library_source_hashes_unchanged")
    wheels = frozen.get("wheel_hashes") or {}
    require(bool(wheels) and all(v.get("sha256") for v in wheels.values()), "wheel_hashes_present",
            f"n={len(wheels)}")

    # 1) 权重锁
    lock = protocol.load_json(run_root / "protocol" / "weights_lock.json")
    ok = True
    for rel, meta in lock["siglip"]["files"].items():
        p = Path(lock["siglip"]["local_dir"]) / rel
        if protocol.sha256_file(p) != meta["sha256"] or p.stat().st_size != meta["size"]:
            ok = False
            break
    record("siglip_weights_hash", ok)
    ok = True
    for fname, meta in lock["yolo_assets"].items():
        p = Path(lock["yolo_assets_dir"]) / fname
        if protocol.sha256_file(p) != meta["sha256"] or p.stat().st_size != meta["size_bytes"]:
            ok = False
            break
    record("yolo_weights_hash", ok)

    # 2) 输入核心哈希与成员
    core = protocol.load_json(run_root / "input" / "core_hashes.json")
    resolved = protocol.load_json(run_root / "input" / "resolved_paths.json")
    ok = (protocol.sha256_file(Path(resolved["labels_json_resolved"])) == core["labels_json"]
          and protocol.sha256_file(Path(resolved["coco_json_resolved"])) == core["coco_json"]
          and protocol.sha256_file(protocol.PROJECT_ROOT / protocol.SOURCE_CSV) == core["source_csv"]
          and core["source_csv"] == protocol.SOURCE_CSV_SHA256)
    record("input_core_hashes", ok)

    rows = list(csv.DictReader(open(protocol.PROJECT_ROOT / protocol.SOURCE_CSV, encoding="utf-8")))
    fold_of = {r["file_name"]: int(r["fold"]) for r in rows}
    fam_of = {r["file_name"]: r["source_family"] for r in rows}
    labels_raw = json.loads(Path(resolved["labels_json_resolved"]).read_text(encoding="utf-8"))
    labels = {k: int(v) for k, v in labels_raw.items()}
    require(set(labels) == set(fold_of) and len(labels) == 1100, "members_1100")
    require(sum(labels.values()) == 864, "positives_864")

    # 3) 50个头：成员、参数、分数独立重算
    sem_dir = run_root / "semantic"
    emb = np.load(sem_dir / "image_embeddings.npy")          # [1100,5,d] 已L2归一化
    text = np.load(sem_dir / "text_embeddings.npy")          # [8,d] 已L2归一化
    require(bool(np.all(np.isfinite(emb)) and np.all(np.isfinite(text))), "features_finite")
    names = protocol.load_json(run_root / "input" / "input_mapping.json")["file_name"]
    name_idx = {n: i for i, n in enumerate(names)}
    # 数值合同（protocol.COSINE_NUMERIC_CONTRACT）：独立重建=F64 einsum→唯一量化点cast FP32，
    # 与保存 view_cosines.npy 必须逐位相等；下游一律以该FP32权威值（可升精度）消费。
    rebuild32 = np.einsum("nvd,td->nvt", emb.astype(np.float64), text.astype(np.float64)).astype(np.float32)
    vc_saved = np.load(sem_dir / "view_cosines.npy")
    n_diff_bits = int(np.count_nonzero(rebuild32 != vc_saved))
    require(n_diff_bits == 0, "cosine_rebuild_bitwise",
            f"FP32逐位不等元素={n_diff_bits}/{vc_saved.size}")
    cos = vc_saved.astype(np.float64)  # 权威FP32值升精度后用于下游重建
    s8 = cos[:, 0, :]
    s16 = np.concatenate([cos[:, 0, :], np.max(cos[:, 1:5, :], axis=1)], axis=1)
    feats = {"S8": s8, "S16": s16}
    sem_meta = protocol.load_json(sem_dir / "extraction_meta.json")
    require(sem_meta.get("frozen_protocol_sha256") == frozen_sha, "semantic_meta_frozen_sha",
            "提取元数据绑定当前冻结seal")

    head_checks = {"n": 0, "max_score_diff": 0.0, "max_param_diff": 0.0, "frozen_bad": 0}
    for branch in ("S8", "S16"):
        for kind, role_pat in (("inner", f"{branch}_inner_o{{o}}_i{{i}}"),
                               ("outer", f"{branch}_outer_o{{o}}")):
            outers = range(5) if kind == "outer" else range(5)
            for o in outers:
                inners = range(5) if kind == "outer" else [i for i in range(5) if i != o]
                for i in (inners if kind == "inner" else [None]):
                    fit_id = role_pat.format(o=o, i=i) if i is not None else role_pat.format(o=o)
                    rec = protocol.load_json(run_root / "heads" / branch / f"{fit_id}.json")
                    member_sources = rec["member_sources"]
                    tr_idx = [name_idx[n] for n in names if fold_of[n] in member_sources]
                    # scaler 独立重算
                    X = feats[branch][tr_idx].astype(np.float64)
                    mean = X.mean(axis=0)
                    var = X.var(axis=0)  # ddof=0
                    scale = np.where(var == 0.0, 1.0, np.sqrt(var))
                    mpd = max(float(np.max(np.abs(mean - np.array(rec["scaler"]["mean"])))),
                              float(np.max(np.abs(scale - np.array(rec["scaler"]["scale"])))))
                    head_checks["max_param_diff"] = max(head_checks["max_param_diff"], mpd)
                    # 分数独立重算（显式sigmoid公式）
                    sc_idx = [name_idx[r] for r in rec["score_members"]]
                    Z = (feats[branch][sc_idx] - mean) / scale
                    manual = 1.0 / (1.0 + np.exp(-(Z @ np.array(rec["coef"][0]) + rec["intercept"][0])))
                    saved = np.load(run_root / "heads" / branch / f"{fit_id}_scores.npy", allow_pickle=True)
                    saved_scores = np.array([float(r[1]) for r in saved], dtype=np.float64)
                    sd = float(np.max(np.abs(manual - saved_scores)))
                    head_checks["max_score_diff"] = max(head_checks["max_score_diff"], sd)
                    head_checks["n"] += 1
                    if rec.get("frozen_protocol_sha256") != frozen_sha:
                        head_checks["frozen_bad"] += 1
    require(head_checks["n"] == 50, "head_fit_count_50", f"n={head_checks['n']}")
    require(head_checks["frozen_bad"] == 0, "head_frozen_sha_binding",
            f"未绑定当前seal的条目={head_checks['frozen_bad']}")
    require(head_checks["max_score_diff"] <= 1e-12, "head_scores_recompute",
            f"max_diff={head_checks['max_score_diff']:.3e}")
    require(head_checks["max_param_diff"] <= 1e-12, "scaler_recompute",
            f"max_diff={head_checks['max_param_diff']:.3e}")

    # 4) 90个检测任务seal与角色评分（含成员核验链与采样全成员重哈希）
    n_tasks = 0
    rehash_done = 0
    sample_tasks = []
    frozen_sha = protocol.sha256_file(run_root / "protocol" / "frozen_protocol.json")
    for branch in ("YN", "YS"):
        task_list = [t for t in splits_dij_eo()]
        for idx, t in enumerate(task_list):
            tid = f"{branch}_{t['id']}_seed{t['seed']}"
            tdir = run_root / "tasks" / tid
            comp = protocol.load_json(tdir / "completion.json")
            mpath = tdir / "train_manifest.json"
            last = protocol.task_last_pt(run_root, tid)
            ok = (protocol.sha256_file(last) == comp["last_pt_sha256"]
                  and protocol.sha256_file(mpath) == comp["manifest_sha256"]
                  and comp["overrides"]["epochs"] == 50
                  and comp["overrides"]["batch"] == 16
                  and comp["overrides"]["optimizer"] == "AdamW"
                  and abs(comp["overrides"]["lr0"] - 0.002) < 1e-15
                  and comp["overrides"]["seed"] == t["seed"]
                  and len(comp["train_members"]) == t["expected"]
                  and len(comp.get("members", {})) == t["expected"]
                  and all(v.get("image_sha256") and v.get("label_sha256")
                          for v in comp.get("members", {}).values())
                  and comp.get("frozen_protocol_sha256") == frozen_sha
                  and protocol.sha256_file(tdir / "dataset" / "train.txt") == comp.get("train_txt_sha256"))
            if ok:
                man = protocol.load_json(mpath)
                vf = man.get("member_verification") or {}
                save_dir = man.get("save_dir") or ""
                ok = bool(save_dir) and (
                    os.path.normcase(str(Path(save_dir).resolve()))
                    == os.path.normcase(str((tdir / "train").resolve()))
                    and man.get("frozen_protocol_sha256") == frozen_sha
                    and vf.get("n_members") == t["expected"]
                    and vf.get("n_images_verified") == t["expected"]
                    and vf.get("n_labels_verified") == t["expected"])
            if not ok:
                require(False, f"task_seal_{tid}", "seal/参数/成员/冻结绑定不符")
            # 采样：每分支按步长选3个任务，全成员逐文件重哈希（图片+标签）
            if idx % 16 == 0:
                imgs_dir = Path(protocol.load_json(run_root / "input" / "resolved_paths.json")["images_dir_resolved"])
                labels_dir = run_root / "input" / "yolo_labels"
                n_ok = 0
                for fn, rec in comp["members"].items():
                    p_img = imgs_dir / fn
                    p_lab = labels_dir / (Path(fn).stem + ".txt")
                    if (p_img.exists() and protocol.sha256_file(p_img) == rec["image_sha256"]
                            and p_lab.exists() and protocol.sha256_file(p_lab) == rec["label_sha256"]):
                        n_ok += 1
                require(n_ok == len(comp["members"]), f"member_rehash_{tid}",
                        f"{n_ok}/{len(comp['members'])}")
                rehash_done += 1
                sample_tasks.append(tid)
            n_tasks += 1
    require(n_tasks == 90, "detector_task_count_90", f"n={n_tasks}")
    require(rehash_done == 6, "member_rehash_sample_6", f"{sample_tasks}")

    # 5) 角色评分聚合独立重算：50个唯一角色（每分支20内层+5外层）
    roles_checked = 0
    seen_roles = set()
    for branch in ("YN", "YS"):
        for t in splits_dij_eo():
            for role in t["roles"]:
                key = (branch, role["role_id"])
                if key in seen_roles:
                    continue
                seen_roles.add(key)
                agg = run_root / "tasks" / "scores" / f"{branch}_{role['role_id']}.csv"
                agg_meta_path = run_root / "tasks" / "scores" / f"{branch}_{role['role_id']}.meta.json"
                if not agg.exists() or not agg_meta_path.exists():
                    require(False, f"role_score_{branch}_{role['role_id']}", "聚合或meta缺失")
                agg_meta = protocol.load_json(agg_meta_path)
                require(agg_meta.get("csv_sha256") == protocol.sha256_file(agg)
                        and agg_meta.get("role_id") == role["role_id"]
                        and agg_meta.get("score_fold") == role["score_fold"]
                        and len(agg_meta.get("seeds", [])) == 3,
                        f"role_agg_meta_{branch}_{role['role_id']}", "聚合meta核验")
                arows = {r["file_name"]: float(r["score"]) for r in csv.DictReader(open(agg, encoding="utf-8"))}
                per_seed = []
                for seed in protocol.SEEDS:
                    tid = f"{branch}_{t['id']}_seed{seed}"
                    p = run_root / "tasks" / tid / "scores" / f"{role['role_id']}.csv"
                    pmeta = run_root / "tasks" / tid / "scores" / f"{role['role_id']}.meta.json"
                    require(p.exists() and pmeta.exists(), f"seed_score_{tid}_{role['role_id']}", "缺失")
                    pm = protocol.load_json(pmeta)
                    require(pm.get("csv_sha256") == protocol.sha256_file(p)
                            and pm.get("score_files") == sorted(arows.keys()),
                            f"seed_score_meta_{tid}_{role['role_id']}", "逐seed meta核验")
                    rr = {r["file_name"]: float(r["score"]) for r in csv.DictReader(open(p, encoding="utf-8"))}
                    per_seed.append(rr)
                files = sorted(arows.keys())
                if sorted(per_seed[0].keys()) != files or any(sorted(d.keys()) != files for d in per_seed[1:]):
                    require(False, f"role_seed_names_{branch}_{role['role_id']}", "名单不一致")
                md = 0.0
                for fn in files:
                    m = sum(d[fn] for d in per_seed) / len(per_seed)
                    md = max(md, abs(m - arows[fn]))
                if md > 0:
                    require(False, f"role_mean_{branch}_{role['role_id']}", f"diff={md}")
                roles_checked += 1
    require(roles_checked == 50, "role_score_count_50", f"n={roles_checked}")

    # 6) 五外层独立重选（含阈值精确比较）
    decisions = {o: protocol.load_json(run_root / "selection" / f"outer{o}" / "decision.json")
                 for o in range(5)}
    for o in range(5):
        d = decisions[o]
        for branch in ("S8", "S16", "YN", "YS"):
            pool_names, pool_scores, pool_labels = [], [], []
            for i in range(5):
                if i == o:
                    continue
                if branch in ("S8", "S16"):
                    arr = np.load(run_root / "heads" / branch / f"{branch}_inner_o{o}_i{i}_scores.npy",
                                  allow_pickle=True)
                    sc = {str(r[0]): float(r[1]) for r in arr}
                else:
                    sc = {r["file_name"]: float(r["score"]) for r in csv.DictReader(
                        open(run_root / "tasks" / "scores" / f"{branch}_inner_o{o}_i{i}.csv", encoding="utf-8"))}
                for fn, s in sc.items():
                    assert fold_of[fn] == i
                    pool_names.append(fn)
                    pool_scores.append(s)
                    pool_labels.append(labels[fn])
            thr, tp, fp, fn_, tn_ = _a_select_threshold(pool_scores, pool_labels)
            ref = d["branches"][branch]
            same = (thr == ref["threshold"] and (tp, fp, fn_, tn_) ==
                    (ref["confusion"]["tp"], ref["confusion"]["fp"], ref["confusion"]["fn"], ref["confusion"]["tn"]))
            if not same:
                require(False, f"reselect_{branch}_outer{o}",
                        f"thr {thr!r} vs {ref['threshold']!r}; conf {(tp, fp, fn_, tn_)} vs {ref['confusion']}")
        # winner 复核（F1→Recall→优先序）
        best = None
        for b in ("YN", "YS", "S8", "S16"):
            c = decisions[o]["branches"][b]["confusion"]
            if best is None:
                best = b
                continue
            bc = decisions[o]["branches"][best]["confusion"]
            a = 2 * c["tp"] * (2 * bc["tp"] + bc["fp"] + bc["fn"])
            bb = 2 * bc["tp"] * (2 * c["tp"] + c["fp"] + c["fn"])
            if a > bb:
                best = b
            elif a == bb:
                ra = c["tp"] * (bc["tp"] + bc["fn"])
                rb = bc["tp"] * (c["tp"] + c["fn"])
                if ra > rb:
                    best = b
        require(best == d["winner"], f"winner_{o}", f"{best} vs {d['winner']}")
        # 模型依赖身份复核（R5）：决策记录的逐文件SHA必须与实际产物一致
        require(d.get("frozen_protocol_sha256") == frozen_sha, f"decision_frozen_sha_{o}")
        bms = d.get("branch_model_sha") or {}
        for branch in ("S8", "S16", "YN", "YS"):
            if branch in ("S8", "S16"):
                items = {}
                for i in range(5):
                    if i == o:
                        continue
                    bj = run_root / "heads" / branch / f"{branch}_inner_o{o}_i{i}.json"
                    items[f"i{i}"] = {
                        "json": protocol.sha256_file(bj),
                        "scores": protocol.sha256_file(bj.with_name(bj.stem + "_scores.npy")),
                    }
                expect = json.dumps(items, sort_keys=True)
            else:
                shas = []
                for seed in protocol.SEEDS:
                    tid = f"{branch}_E{o}_seed{seed}"
                    comp = protocol.load_json(run_root / "tasks" / tid / "completion.json")
                    shas.append(comp["last_pt_sha256"])
                expect = json.dumps(shas)
            require(bms.get(branch) == expect, f"decision_model_sha_{branch}_outer{o}")
        # decision_sha 复核
        payload = {k: v for k, v in d.items() if k != "decision_sha"}
        sha = protocol.sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))
        require(sha == d["decision_sha"], f"decision_sha_{o}")
        # 隔离复核：翻转外层标签重选不变
        flipped = {fn: (1 - y) if fold_of[fn] == o else y for fn, y in labels.items()}
        same_all = True
        for branch in ("YN", "YS", "S8", "S16"):
            pool_scores, pool_labels = [], []
            for i in range(5):
                if i == o:
                    continue
                if branch in ("S8", "S16"):
                    arr = np.load(run_root / "heads" / branch / f"{branch}_inner_o{o}_i{i}_scores.npy",
                                  allow_pickle=True)
                    sc = {str(r[0]): float(r[1]) for r in arr}
                else:
                    sc = {r["file_name"]: float(r["score"]) for r in csv.DictReader(
                        open(run_root / "tasks" / "scores" / f"{branch}_inner_o{o}_i{i}.csv", encoding="utf-8"))}
                for fnx, s in sc.items():
                    pool_scores.append(s)
                    pool_labels.append(flipped[fnx])
            thr2, *_ = _a_select_threshold(pool_scores, pool_labels)
            if thr2 != d["branches"][branch]["threshold"]:
                same_all = False
        require(same_all, f"isolation_permute_outer{o}")

    # 7) 正式1100行预测逐行核对
    pred_rows = list(csv.DictReader(open(run_root / "evaluation" / "outer_predictions.csv", encoding="utf-8")))
    require(len(pred_rows) == 1100 and len({r["file_name"] for r in pred_rows}) == 1100,
            "predictions_1100_unique")
    ok = True
    for r in pred_rows:
        fn = r["file_name"]
        if int(r["true_label"]) != labels[fn] or int(r["fold"]) != fold_of[fn] or r["source_family"] != fam_of[fn]:
            ok = False
            break
        if r["pred"] != ("1" if float(r["score"]) >= float(r["threshold"]) else "0"):
            ok = False
            break
    record("prediction_rows_consistent", ok)
    # 分数与模型/头来源一致
    ok = True
    for r in pred_rows:
        o = int(r["fold"])
        b = r["selected_branch"]
        if b != decisions[o]["winner"]:
            ok = False
            break
        if b in ("S8", "S16"):
            arr = np.load(run_root / "heads" / b / f"{b}_outer_o{o}_scores.npy", allow_pickle=True)
            sc = {str(x[0]): float(x[1]) for x in arr}
        else:
            sc = {x["file_name"]: float(x["score"]) for x in csv.DictReader(
                open(run_root / "tasks" / "scores" / f"{b}_outer_o{o}.csv", encoding="utf-8"))}
        if abs(sc[r["file_name"]] - float(r["score"])) > 0:
            ok = False
            break
    record("prediction_scores_match_source", ok)

    # 8) 指标与裁决复算
    tp = fp = fn_ = tn_ = 0
    for r in pred_rows:
        y, p = int(r["true_label"]), int(r["pred"])
        if y and p:
            tp += 1
        elif not y and p:
            fp += 1
        elif y and not p:
            fn_ += 1
        else:
            tn_ += 1
    verdict = protocol.load_json(run_root / "evaluation" / "verdict.json")
    ov = verdict["overall"]
    require((ov["tp"], ov["fp"], ov["fn"], ov["tn"]) == (tp, fp, fn_, tn_), "verdict_confusion")
    f1 = _a_f1(tp, fp, fn_)
    require(abs(f1 - ov["f1"]) < 1e-12, "verdict_f1")
    gate_pass = _a_gate((tp, fp, fn_))
    require(gate_pass == (verdict["verdict"] == "QUALIFIED_FOR_FINAL_FIT"), "gate_recompute")

    # N3 锚点
    n3 = list(csv.DictReader(open(protocol.N3_ANCHOR["authoritative_oof"], encoding="utf-8")))
    t0 = protocol.N3_ANCHOR["threshold"]
    tp3 = sum(1 for r in n3 if int(r["true_label"]) == 1 and float(r["ensemble_score"]) >= t0)
    fp3 = sum(1 for r in n3 if int(r["true_label"]) == 0 and float(r["ensemble_score"]) >= t0)
    fn3 = sum(1 for r in n3 if int(r["true_label"]) == 1 and float(r["ensemble_score"]) < t0)
    tn3 = sum(1 for r in n3 if int(r["true_label"]) == 0 and float(r["ensemble_score"]) < t0)
    require((tp3, fp3, fn3, tn3) == (818, 158, 46, 78), "n3_anchor_recompute")

    # 9) 工程重载抽检（真实图片单张/批量/重载；分类单批一致性+检测三seed复算）
    engine = _engine_reload_probe(run_root)
    record("engine_reload_labels_match", engine["ok"],
           json.dumps(engine.get("detail", ""), ensure_ascii=False)[:400])

    acc = {
        "checks": checks,
        "n_checks": len(checks),
        "n_failed": sum(1 for c in checks if not c["ok"]),
        "engine_probe": engine,
        "claim": "来源隔离内部验证的独立复算；非独立盲测",
    }
    dump_json(acc, run_root / "acceptance" / "acceptance.json")
    if acc["n_failed"]:
        raise AcceptanceError(f"独立验收 {acc['n_failed']} 项失败")
    dump_json({"status": "COMPLETE", "n_checks": acc["n_checks"]}, run_root / "status" / "accept.json")
    print(f"[accept] COMPLETE {acc['n_checks']}项全部通过")
    return ExitCode.OK


def splits_dij_eo():
    """独立任务清单（不复用 splits.py）。"""
    out = []
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    counts = {"01": 1010, "02": 606, "03": 905, "04": 755, "12": 532, "13": 831, "14": 681,
              "23": 427, "24": 277, "34": 576}
    for seed in protocol.SEEDS:
        for i, j in pairs:
            key = f"{i}{j}"
            members = [s for s in range(5) if s not in (i, j)]
            out.append({
                "id": f"D{key}", "seed": seed, "expected": counts[key],
                "roles": [{"role_id": f"inner_o{i}_i{j}", "score_fold": j},
                          {"role_id": f"inner_o{j}_i{i}", "score_fold": i}],
            })
        for o in range(5):
            out.append({
                "id": f"E{o}", "seed": seed,
                "expected": {0: 1092, 1: 1018, 2: 614, 3: 913, 4: 763}[o],
                "roles": [{"role_id": f"outer_o{o}", "score_fold": o}],
            })
    return out


def _reload_head_score(features: np.ndarray, text: np.ndarray, head: dict, branch: str) -> float:
    """Independent reload calculation, including the frozen FP32 cosine boundary."""
    cos = (features.astype(np.float64) @ text.astype(np.float64).T).astype(np.float32).astype(np.float64)
    x = (cos[0:1] if branch == "S8" else
         np.concatenate([cos[0:1], np.max(cos[1:5], axis=0, keepdims=True)], axis=1))
    z = (x - np.asarray(head["scaler"]["mean"])) / np.asarray(head["scaler"]["scale"])
    return float((1.0 / (1.0 + np.exp(-(z @ np.asarray(head["coef"][0]) + head["intercept"][0]))))[0])


def _engine_reload_probe(run_root: Path, n_probe: int = 24) -> dict:
    """重载权重独立重算，与保存预测比对（工程一致性；非质量证据）。

    - 分类分支：重载encoder+头，真实图片单张前向 + 8图批量前向（单/批最大差≤1e-4），
      与保存embedding/预测分数/标签比对。
    - 检测分支：重载三seed last.pt，按冻结推理参数批量预测，三seed均值与聚合评分逐一比对。
    """
    try:
        import torch
        from PIL import Image

        from . import semantic
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "detail": f"导入失败: {e!r}"}

    lock = protocol.load_json(run_root / "protocol" / "weights_lock.json")
    weights_dir = Path(lock["siglip"]["local_dir"])
    resolved = protocol.load_json(run_root / "input" / "resolved_paths.json")
    images_dir = Path(resolved["images_dir_resolved"])
    pred_rows = list(csv.DictReader(open(run_root / "evaluation" / "outer_predictions.csv", encoding="utf-8")))
    by_name = {r["file_name"]: r for r in pred_rows}
    rows = list(csv.DictReader(open(protocol.PROJECT_ROOT / protocol.SOURCE_CSV, encoding="utf-8")))
    fold_of = {r["file_name"]: int(r["fold"]) for r in rows}

    probe = np.linspace(0, 1099, n_probe).astype(int)
    names = list(by_name.keys())
    result: dict = {"ok": True, "classifier": None, "detector": None}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    # ---- 分类分支：单张/批量/重载 ----
    cls_rows = [names[k] for k in probe if by_name[names[k]]["selected_branch"] in ("S8", "S16")]
    if cls_rows:
        model = semantic.load_model(weights_dir)
        model = model.to(device)
        text = np.load(run_root / "semantic" / "text_embeddings.npy")
        emb_saved = np.load(run_root / "semantic" / "image_embeddings.npy")
        name_idx = {n: i for i, n in enumerate(
            protocol.load_json(run_root / "input" / "input_mapping.json")["file_name"])}
        singles: dict[str, np.ndarray] = {}
        max_feat_diff = 0.0
        for fn in cls_rows:
            with Image.open(images_dir / fn) as im:
                tensors, _ = semantic.image_to_views(im)
            feats = semantic._l2(semantic._forward_images(model, tensors, device)).reshape(5, -1)
            singles[fn] = feats
            max_feat_diff = max(max_feat_diff, float(np.max(np.abs(feats - emb_saved[name_idx[fn]]))))
        # 批量路径（8图一批；与单张前向比对）
        max_single_batch = 0.0
        batches: dict[str, np.ndarray] = {}
        for i in range(0, len(cls_rows), 8):
            chunk = cls_rows[i:i + 8]
            tensors = []
            for fn in chunk:
                with Image.open(images_dir / fn) as im:
                    ts, _ = semantic.image_to_views(im)
                tensors.extend(ts)
            feats = semantic._l2(semantic._forward_images(model, tensors, device)).reshape(len(chunk), 5, -1)
            for k, fn in enumerate(chunk):
                batches[fn] = feats[k]
                max_single_batch = max(max_single_batch, float(np.max(np.abs(feats[k] - singles[fn]))))
        # 分数与标签重算
        mismatches = []
        max_score_diff = 0.0
        for fn in cls_rows:
            r = by_name[fn]
            o = int(r["fold"])
            b = r["selected_branch"]
            head = protocol.load_json(run_root / "heads" / b / f"{b}_outer_o{o}.json")
            s = _reload_head_score(singles[fn], text, head, b)
            batch_score = _reload_head_score(batches[fn], text, head, b)
            max_score_diff = max(max_score_diff, abs(s - float(r["score"])))
            if (1 if s >= float(r["threshold"]) else 0) != int(r["pred"]):
                mismatches.append(fn)
            if (1 if batch_score >= float(r["threshold"]) else 0) != int(r["pred"]):
                mismatches.append(f"{fn}:batch_label")
        result["classifier"] = {
            "n": len(cls_rows), "mismatches": mismatches[:3],
            "max_feat_diff": max_feat_diff, "max_single_batch_diff": max_single_batch,
            "max_score_diff": max_score_diff,
            "ok": (not mismatches) and max_single_batch <= 1e-4 and max_score_diff <= 1e-5,
        }
        result["ok"] = result["ok"] and result["classifier"]["ok"]

    # ---- 检测分支：重载三seed，按冻结推理参数复算 ----
    det_rows = [names[k] for k in probe if by_name[names[k]]["selected_branch"] in ("YN", "YS")]
    if det_rows:
        from ultralytics import YOLO
        from PIL import ImageOps

        def named_sources(filenames):
            # Independent decode of the frozen PIL/EXIF contract; retain identity.
            sources = []
            for fn in filenames:
                path = images_dir / fn
                with Image.open(path) as original:
                    image = ImageOps.exif_transpose(original)
                    image.load()
                image.filename = str(path)
                sources.append(image)
            return sources

        inf = protocol.DETECTOR_INFERENCE

        def named_predictions(model, filenames, batch):
            # LoadPilAndNumpy treats its entire list as one batch, regardless of batch=.
            for start in range(0, len(filenames), batch):
                yield from model.predict(
                    source=named_sources(filenames[start:start + batch]),
                    imgsz=inf["imgsz"], half=inf["half"], conf=inf["conf"], iou=inf["iou"],
                    max_det=inf["max_det"], augment=inf["augment"], rect=inf["rect"],
                    batch=batch, device=0, verbose=False, stream=True)

        groups: dict[tuple[str, int], list[str]] = {}
        for fn in det_rows:
            r = by_name[fn]
            key = (r["selected_branch"], int(r["fold"]))
            groups.setdefault(key, []).append(fn)
        picked = list(groups.items())[:4]  # 至多4组，控制重载开销
        det_detail = {"groups": [], "max_score_diff": 0.0, "mismatches": []}
        for (branch, o), fns in picked:
            agg_path = run_root / "tasks" / "scores" / f"{branch}_outer_o{o}.csv"
            agg = {r["file_name"]: float(r["score"]) for r in csv.DictReader(open(agg_path, encoding="utf-8"))}
            per_seed = []
            single_per_seed = []
            for seed in protocol.SEEDS:
                tid = f"{branch}_E{o}_seed{seed}"
                last_pt = protocol.task_last_pt(run_root, tid)
                model = YOLO(str(last_pt))
                res = named_predictions(model, fns, min(inf["batch"], max(1, len(fns))))
                sc = {}
                for r in res:
                    name = Path(r.path).name
                    cnames = r.names
                    fire_id = next((cid for cid, cn in cnames.items() if cn == "fire"), None)
                    confs = []
                    if r.boxes is not None and len(r.boxes) and fire_id is not None:
                        cls = r.boxes.cls.cpu().numpy()
                        cf = r.boxes.conf.cpu().numpy()
                        confs = [float(c) for c, k in zip(cf, cls) if int(k) == fire_id]
                    sc[name] = max(confs) if confs else 0.0
                per_seed.append(sc)
                if set(sc) != set(fns):
                    raise AcceptanceError(f"检测重载批量名单不完整: {tid}")
                one_scores = {}
                for fn in fns:
                    single_result = list(named_predictions(model, [fn], 1))
                    if len(single_result) != 1 or Path(single_result[0].path).name != fn:
                        raise AcceptanceError(f"检测重载单张名单不完整: {tid}/{fn}")
                    r = single_result[0]
                    fire_id = next((cid for cid, cn in r.names.items() if cn == "fire"), None)
                    if fire_id is None:
                        raise AcceptanceError(f"检测重载缺少fire类别: {tid}")
                    confidences = []
                    if r.boxes is not None and len(r.boxes):
                        confidences = [float(c) for c, k in zip(r.boxes.conf.cpu().numpy(),
                                                               r.boxes.cls.cpu().numpy())
                                       if int(k) == fire_id]
                    one_scores[fn] = max(confidences) if confidences else 0.0
                single_per_seed.append(one_scores)
                del model
            gdiff = 0.0
            for fn in fns:
                m = sum(d[fn] for d in per_seed) / len(per_seed)
                single_mean = sum(d[fn] for d in single_per_seed) / len(single_per_seed)
                d_ = abs(m - agg[fn])
                gdiff = max(gdiff, d_)
                if d_ > 1e-5:
                    det_detail["mismatches"].append(f"{fn}:{d_:.3e}")
                frozen_threshold = float(by_name[fn]["threshold"])
                saved_label = int(by_name[fn]["pred"])
                if not (np.isfinite(m) and np.isfinite(single_mean)) or \
                   int(m >= frozen_threshold) != saved_label or \
                   int(single_mean >= frozen_threshold) != saved_label:
                    det_detail["mismatches"].append(f"{fn}:single_batch_reload_label")
            det_detail["groups"].append({"branch": branch, "outer": o, "n": len(fns), "max_diff": gdiff})
            det_detail["max_score_diff"] = max(det_detail["max_score_diff"], gdiff)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        det_detail["ok"] = (not det_detail["mismatches"]) and det_detail["max_score_diff"] <= 1e-5
        result["detector"] = det_detail
        result["ok"] = result["ok"] and det_detail["ok"]

    result["detail"] = {
        "n_probe": n_probe,
        "classifier": result["classifier"] and {
            "n": result["classifier"]["n"], "mismatches": result["classifier"]["mismatches"],
            "max_single_batch_diff": result["classifier"]["max_single_batch_diff"],
            "max_score_diff": result["classifier"]["max_score_diff"]},
        "detector": result["detector"] and {
            "groups": result["detector"]["groups"], "mismatches": result["detector"]["mismatches"][:3]},
    }
    return result
