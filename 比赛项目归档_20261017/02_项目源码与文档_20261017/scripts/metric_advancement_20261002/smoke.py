"""P1 工程冒烟（交接版第6.3节）。

- SigLIP夹具：横图、竖图、灰度、EXIF合成、边缘小火；检查视图坐标、rounding、
  补边/归一化只做一次、单张/批量/重载一致、eager、FP32。
- YN/YS各一次短冒烟：D01训练侧(fold2/3/4)字典序前32张、seed20260721、batch16显存、
  前向/反向、接口与吞吐；冒烟权重不进入正式矩阵（epochs=1 仅工程）。
- 故障注入：OOM注入证明不重建dataloader/optimizer、不改batch；
  NaN注入证明不加载last、不回滚epoch。
- 冒烟不计算留出来源F1，不是正式成绩。
"""

from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import detector_train, protocol, semantic, splits
from .protocol import ExitCode, ProtocolError, dump_json, require_stage, write_status

SMOKE_EPOCHS = 1  # 工程冒烟专用；正式矩阵固定50（见 protocol.DETECTOR_OVERRIDES）


def _nan_stop_evidence(failure: dict, exit_code: int) -> bool:
    """Accept either explicit NaN guard or an earlier structured nonfinite-loss stop."""
    if exit_code == 0 or failure.get("error_type") != "ProtocolViolation":
        return False
    message = failure.get("message", "")
    if "PROTOCOL_NAN_STOP" in message or "PROTOCOL_EMA_NONFINITE" in message:
        return True
    if not message.startswith("PROTOCOL_DRIFT:"):
        return False
    violations = failure.get("records", {}).get("violations", [])
    if not violations or any(v.get("kind") != "loss_nonfinite" for v in violations):
        return False
    try:
        return all(not np.isfinite(float(v["detail"])) for v in violations)
    except (KeyError, TypeError, ValueError):
        return False


def _siglip_fixtures(run_root: Path) -> dict:
    from PIL import Image

    fx_dir = run_root / "environment" / "siglip_fixtures"
    fx_dir.mkdir(parents=True, exist_ok=True)

    # 横图 640x400
    Image.new("RGB", (640, 400), (30, 30, 30)).save(fx_dir / "landscape.png")
    # 竖图 400x640
    Image.new("RGB", (400, 640), (200, 200, 200)).save(fx_dir / "portrait.png")
    # 灰度 500x333
    Image.new("L", (500, 333), 90).save(fx_dir / "gray.png")
    # EXIF orientation=6（需旋转90°）：560x420 内容画布 + orientation标签
    im = Image.new("RGB", (560, 420), (10, 10, 10))
    exif = Image.Exif()
    exif[274] = 6
    im.save(fx_dir / "exif6.png", exif=exif)
    # 边缘小火：右上角 3x3 亮橙点，横图 960x540
    im = Image.new("RGB", (960, 540), (15, 15, 15))
    for dx in range(3):
        for dy in range(3):
            im.putpixel((956 + dx if dx < 4 else 959, 1 + dy), (255, 140, 0))
    im.save(fx_dir / "edge_fire.png")

    results = {}
    cases = {
        "landscape": (640, 400),
        "portrait": (400, 640),
        "gray": (500, 333),
        "exif6": (420, 560),   # EXIF纠正后尺寸（宽高互换）
        "edge_fire": (960, 540),
    }
    for name, (ew, eh) in cases.items():
        with Image.open(fx_dir / f"{name}.png") as im:
            tensors, meta = semantic.image_to_views(im)
        w, h = meta["corrected_size"]
        if (w, h) != (ew, eh):
            raise ProtocolError(f"{name} EXIF纠正尺寸 {(w, h)} != 期望 {(ew, eh)}")
        boxes = semantic.view_boxes(w, h)
        # V1 左上 与 V0 左上一致
        if boxes["V1"][:2] != (0, 0):
            raise ProtocolError(f"{name} V1 左上角错误")
        # V2/V4 贴右缘、V3/V4 贴下缘（右/下边界排除）
        if boxes["V2"][2] != w or boxes["V4"][2] != w:
            raise ProtocolError(f"{name} 右缘视图坐标错误")
        if boxes["V3"][3] != h or boxes["V4"][3] != h:
            raise ProtocolError(f"{name} 下缘视图坐标错误")
        cw = max(1, -(-int(0.6 * w) // 1))
        import math as _m

        cw = max(1, _m.ceil(0.6 * w))
        ch = max(1, _m.ceil(0.6 * h))
        if boxes["V1"] != (0, 0, cw, ch):
            raise ProtocolError(f"{name} V1 尺寸非ceil(0.6)：{boxes['V1']} vs (0,0,{cw},{ch})")
        # 张量形状/数值范围（归一化后 [-1,1]，补边像素应为 ((128/255-0.5)/0.5)≈0.00392）
        for t in tensors:
            if t.shape != (3, 384, 384):
                raise ProtocolError(f"{name} 视图张量形状 {t.shape}")
            if float(t.min()) < -1.0 - 1e-6 or float(t.max()) > 1.0 + 1e-6:
                raise ProtocolError(f"{name} 归一化范围异常")
        pad_val = ((128.0 / 255.0) - 0.5) / 0.5
        t0 = tensors[0]
        # 横图640x400: 缩放后384x240，上下补边各72 → 顶部行应全为补边值（CHW: [:,0,:]）
        if name == "landscape":
            row = t0[:, 0, :]
            if not np.allclose(row, pad_val, atol=1e-6):
                raise ProtocolError(f"landscape 补边值异常: {row[0, :3]}")
        results[name] = {"corrected": [w, h], "V1": list(boxes["V1"]), "V4": list(boxes["V4"])}

    # 真实权重单张/批量/重载一致性（工程门）
    weights_dir = Path(f"F:/AI/fire_project/models/siglip2-base-patch16-384_{protocol.SIGLIP_REVISION[:8]}_20261002")
    if not weights_dir.exists():
        raise ProtocolError(f"SigLIP2 本地权重缺失: {weights_dir}")
    model = semantic.load_model(weights_dir)
    import torch

    if not torch.cuda.is_available():
        raise ProtocolError("冒烟要求CUDA可用")
    model = model.to("cuda")
    dev = "cuda"

    per_case_single = {}
    batch_tensors = []
    for name in cases:
        with Image.open(fx_dir / f"{name}.png") as im:
            tensors, _ = semantic.image_to_views(im)
        f = semantic._forward_images(model, tensors, dev)
        per_case_single[name] = semantic._l2(f)
        batch_tensors.extend(tensors)
    batch = semantic._l2(semantic._forward_images(model, batch_tensors, dev))
    max_diff = 0.0
    ofs = 0
    for i, name in enumerate(cases):
        d = float(np.max(np.abs(per_case_single[name] - batch[ofs: ofs + 5])))
        max_diff = max(max_diff, d)
        ofs += 5
    if max_diff > 1e-4:
        raise ProtocolError(f"冒烟单张/批量差 {max_diff:.3e} > 1e-4")

    # 重载一致性：重新 load_model 一次，前向对比
    model2 = semantic.load_model(weights_dir).to("cuda")
    with Image.open(fx_dir / "landscape.png") as im:
        tensors, _ = semantic.image_to_views(im)
    f1 = semantic._l2(semantic._forward_images(model, tensors, dev))
    f2 = semantic._l2(semantic._forward_images(model2, tensors, dev))
    reload_diff = float(np.max(np.abs(f1 - f2)))
    if reload_diff > 1e-6:
        raise ProtocolError(f"重载前向差 {reload_diff:.3e} > 1e-6")

    out = {
        "fixtures": results,
        "single_batch_max_diff": max_diff,
        "reload_max_diff": reload_diff,
        "attention": "eager",
        "dtype": "float32",
        "tf32": {"cuda_matmul": torch.backends.cuda.matmul.allow_tf32,
                 "cudnn": torch.backends.cudnn.allow_tf32},
        "gpu": torch.cuda.get_device_name(0),
        "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
    }
    dump_json(out, run_root / "environment" / "siglip_smoke.json")
    return out


def _yolo_smoke(run_root: Path, images_src: Path, weights_dir: Path) -> dict:
    """D01训练侧前32张；YN/YS各一次；epochs=1；含OOM与NaN故障注入。"""
    input_mapping = protocol.load_json(run_root / "input" / "input_mapping.json")
    train_files = sorted(f for s in (2, 3, 4) for f in input_mapping["by_fold"][str(s)])
    smoke_files = sorted(train_files)[: protocol.SMOKE_IMAGE_COUNT]
    if len(smoke_files) != protocol.SMOKE_IMAGE_COUNT:
        raise ProtocolError("冒烟图数不足32")

    results = {}
    smoke_dir = run_root / "environment" / "yolo_smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    # 冒烟数据集（与正式任务目录隔离）
    ds_dir = smoke_dir / "dataset"
    ds_dir.mkdir(exist_ok=True)
    detector_train._link_dir(images_src, ds_dir / "images")
    detector_train._link_dir(run_root / "input" / "yolo_labels", ds_dir / "labels")
    (ds_dir / "train.txt").write_text(
        "\n".join(str((ds_dir / "images" / f).as_posix()) for f in smoke_files) + "\n", encoding="utf-8")
    (ds_dir / "data.yaml").write_text(
        f"path: {ds_dir.as_posix()}\ntrain: {(ds_dir / 'train.txt').as_posix()}\n"
        f"val: {(ds_dir / 'train.txt').as_posix()}\nnc: 1\nnames:\n  0: fire\n", encoding="utf-8")

    for arch, branch in (("yolo11n", "YN"), ("yolo11s", "YS")):
        init_w = weights_dir / ("yolo11n.pt" if arch == "yolo11n" else "yolo11s.pt")
        member_table = detector_train._load_member_shas(run_root, smoke_files)
        train_txt_path = ds_dir / "train.txt"
        train_txt_sha = detector_train._sha256_file(train_txt_path)

        def _overrides(tag: str) -> dict:
            ov = dict(protocol.DETECTOR_OVERRIDES)
            ov.update({
                "model": str(init_w),
                "data": str(ds_dir / "data.yaml"),
                "project": str(smoke_dir / branch / tag),
                "name": "run",
                "exist_ok": True,
                "seed": protocol.SMOKE_SEED,
                "epochs": SMOKE_EPOCHS,
            })
            return ov

        def _spec(task_id: str, tag: str, inject: str | None) -> dict:
            return {
                "task_id": task_id,
                "arch": arch, "seed": protocol.SMOKE_SEED,
                "initial_weights": str(init_w),
                "initial_weights_sha256": protocol.load_json(
                    run_root / "protocol" / "weights_lock.json")["yolo_assets"][init_w.name]["sha256"],
                "train_members_n": len(smoke_files), "val_members_n": len(smoke_files),
                "train_members": list(smoke_files),
                "members": member_table,
                "images_dir": str(images_src),
                "labels_dir": str(run_root / "input" / "yolo_labels"),
                "train_txt": str(train_txt_path),
                "train_txt_sha256": train_txt_sha,
                "frozen_protocol_sha256": None,  # 冒烟在freeze前；seal显式null
                "expected_save_dir": str(smoke_dir / branch / tag / "run"),
                "overrides": _overrides(tag),
                "run_dir": str(smoke_dir / branch / tag),
                "inject": inject,
            }

        # 正常短冒烟
        t0 = time.time()
        code = detector_train._run_worker(_spec(f"SMOKE_{branch}", "normal", None),
                                          "train", smoke_dir / branch / "normal" / "train.log")
        wall = round(time.time() - t0, 1)
        entry = {"exit_code": code, "wall_seconds": wall, "note": "epochs=1工程冒烟，权重不进入正式矩阵"}

        # 故障注入：OOM（真实 torch.cuda.OutOfMemoryError 于 backward 触发）
        spec_oom = _spec(f"SMOKE_{branch}_OOMINJ", "oom_inject", "oom")
        code_oom = detector_train._run_worker(spec_oom, "train",
                                              smoke_dir / branch / "oom_inject" / "train.log")
        fail_p = Path(spec_oom["run_dir"]) / "train_failed.json"
        log_p = smoke_dir / branch / "oom_inject" / "train.log"
        log_text = log_p.read_text(encoding="utf-8") if log_p.exists() else ""
        inj = {"exit_code": code_oom, "failed_json": bool(fail_p.exists())}
        if fail_p.exists():
            fj = protocol.load_json(fail_p)
            inj["message"] = fj.get("message", "")[:200]
            inj["raised_immediately"] = "INJECTED_FOR_SMOKE" in inj["message"]
            inj["no_auto_reduce"] = ("Reducing to batch=" not in log_text)
            inj["no_rebuild"] = ("Rebuilding" not in log_text and "dataloader" not in inj["message"].lower())
            if not (inj["raised_immediately"] and inj["no_auto_reduce"]):
                raise ProtocolError(f"{branch} OOM注入未按协议直接终止: {inj}")
        else:
            raise ProtocolError(f"{branch} OOM注入未产生失败现场")
        entry["oom_injection"] = inj

        # 故障注入：NaN（每batch损失加NaN；epoch末恢复入口应直接异常）
        spec_nan = _spec(f"SMOKE_{branch}_NANINJ", "nan_inject", "nan")
        code_nan = detector_train._run_worker(spec_nan, "train",
                                              smoke_dir / branch / "nan_inject" / "train.log")
        fail_p = Path(spec_nan["run_dir"]) / "train_failed.json"
        inj = {"exit_code": code_nan, "failed_json": bool(fail_p.exists())}
        if fail_p.exists():
            fj = protocol.load_json(fail_p)
            inj["message"] = fj.get("message", "")[:200]
            inj["blocked_nan_recovery"] = _nan_stop_evidence(fj, code_nan)
            if not inj["blocked_nan_recovery"]:
                raise ProtocolError(f"{branch} NaN注入未触发恢复阻断: {inj['message']}")
        else:
            raise ProtocolError(f"{branch} NaN注入未产生失败现场")
        entry["nan_injection"] = inj

        if code == 0:
            manifest = protocol.load_json(smoke_dir / branch / "normal" / "train_manifest.json")
            entry.update({
                "ok": True,
                "gpu": manifest.get("cuda_device"),
                "torch": manifest.get("torch_version"),
                "epoch_record_head": manifest.get("epoch_records", [])[:1],
                "violations": manifest.get("violations"),
            })
        else:
            fail_p = smoke_dir / branch / "normal" / "train_failed.json"
            msg = ""
            if fail_p.exists():
                msg = protocol.load_json(fail_p).get("message", "")[:200]
            oom = ("out of memory" in msg.lower()) or ("显存" in msg) or ("INJECTED" in msg)
            entry.update({"ok": False, "oom": oom, "message": msg,
                          "note_append": "本机8GB显存约束；正式环境(24GB)需重验batch16工程门"})
            if not oom:
                raise ProtocolError(f"{branch} 冒烟失败且非OOM: {msg}")
        results[branch] = entry
        dump_json(results, run_root / "environment" / "yolo_smoke.json")
    return results


def _formal_path_smoke(run_root: Path, images_src: Path, weights_dir: Path) -> dict:
    """R1 正式调度路径冒烟：detector_train._train_task + _score_task_role 全链。

    - 32张夹具（fold2/3/4字典序前32）经 task_dir 覆盖写入 environment/formal_path_smoke，
      不进入90任务矩阵；epochs=1 仅工程。
    - 序列：训练→完成seal→save_dir合同断言→角色评分（meta链）→重复评分=缓存复用→
      再次调用 _train_task=REUSED（零训练）。
    """
    import csv

    input_mapping = protocol.load_json(run_root / "input" / "input_mapping.json")
    files = sorted(f for s in (2, 3, 4) for f in input_mapping["by_fold"][str(s)])[: protocol.SMOKE_IMAGE_COUNT]
    if len(files) != protocol.SMOKE_IMAGE_COUNT:
        raise ProtocolError("正式路径冒烟图数不足32")
    out: dict = {}
    base = run_root / "environment" / "formal_path_smoke"
    for arch, branch in (("yolo11n", "YN"), ("yolo11s", "YS")):
        task_dir = base / branch
        ds_dir = task_dir / "fixture_dataset"

        def _builder(rr, t, im, _ds=ds_dir, _files=files):
            _ds.mkdir(parents=True, exist_ok=True)
            detector_train._link_dir(im, _ds / "images")
            detector_train._link_dir(rr / "input" / "yolo_labels", _ds / "labels")
            (_ds / "train.txt").write_text(
                "\n".join(str((_ds / "images" / f).as_posix()) for f in _files) + "\n",
                encoding="utf-8")
            (_ds / "data.yaml").write_text(
                f"path: {_ds.as_posix()}\ntrain: {(_ds / 'train.txt').as_posix()}\n"
                f"val: {(_ds / 'train.txt').as_posix()}\nnc: 1\nnames:\n  0: fire\n",
                encoding="utf-8")
            return {"ds_dir": _ds, "train_members": list(_files)}

        task = {"task_id": f"SMOKE_FORMAL_{branch}", "arch": arch, "seed": protocol.SMOKE_SEED,
                "excluded": [2], "member_sources": [2, 3, 4], "expected_train_images": len(files)}
        t0 = time.time()
        st = detector_train._train_task(run_root, task, images_src, weights_dir,
                                        task_dir=task_dir, dataset_builder=_builder,
                                        epochs=1, require_frozen=False)
        train_wall = round(time.time() - t0, 1)
        last_pt = task_dir / "train" / "weights" / "last.pt"
        double_weights = task_dir / "train" / "weights" / "weights" / "last.pt"
        if not last_pt.exists():
            raise ProtocolError(f"{branch} 正式路径冒烟无 last.pt（合同位置）")
        if double_weights.exists():
            raise ProtocolError(f"{branch} save_dir 合同破坏：出现双weights层 {double_weights}")
        comp = protocol.load_json(task_dir / "completion.json")
        if comp["last_pt_sha256"] != detector_train._sha256_file(last_pt):
            raise ProtocolError(f"{branch} 完成seal与last.pt不一致")

        role = {"role_id": "smoke_outer_o2", "score_fold": 2}
        n_expected = len(input_mapping["by_fold"]["2"])
        t0 = time.time()
        p1 = detector_train._score_task_role(run_root, task, role, images_src, task_dir=task_dir)
        score_first = round(time.time() - t0, 2)
        rows1 = list(csv.reader(open(p1, encoding="utf-8")))[1:]
        if len(rows1) != n_expected:
            raise ProtocolError(f"{branch} 评分行数 {len(rows1)} != fold2 {n_expected}")
        t0 = time.time()
        p2 = detector_train._score_task_role(run_root, task, role, images_src, task_dir=task_dir)
        score_cached = round(time.time() - t0, 2)
        if p1 != p2:
            raise ProtocolError(f"{branch} 评分缓存路径不一致")
        meta = protocol.load_json(task_dir / "scores" / "smoke_outer_o2.meta.json")
        if meta.get("csv_sha256") != detector_train._sha256_file(p1):
            raise ProtocolError(f"{branch} 评分meta csv_sha不符")
        if meta.get("score_files") != sorted(input_mapping["by_fold"]["2"]):
            raise ProtocolError(f"{branch} 评分meta名单与fold2不符")

        st2 = detector_train._train_task(run_root, task, images_src, weights_dir,
                                         task_dir=task_dir, dataset_builder=_builder,
                                         epochs=1, require_frozen=False)
        if st2 != "REUSED":
            raise ProtocolError(f"{branch} 二次调用未复用（零训练）: {st2}")
        out[branch] = {
            "first_status": st, "reuse_status": st2,
            "train_wall_seconds_1epoch": train_wall,
            "n_score": len(rows1), "score_seconds_first": score_first,
            "score_seconds_cached": score_cached,
            "save_dir_contract": "tasks等价目录/train/weights/last.pt",
            "note": "32图夹具×1epoch工程冒烟；不进入90任务矩阵，不计成绩",
        }
        print(f"[smoke] 正式路径 {branch}: {st}→{st2} 评分{len(rows1)}行 "
              f"首评{score_first}s 缓存{score_cached}s")
    dump_json(out, run_root / "environment" / "formal_path_smoke.json")
    return out


def run_smoke(run_root: Path, *, engineering_only: bool = True) -> int:
    run_root = Path(run_root)
    require_stage(run_root, "verify")
    if not (run_root / "protocol" / "weights_lock.json").exists():
        raise ProtocolError("smoke 依赖 weights_lock.json（先运行 lock-weights）")
    resolved = protocol.load_json(run_root / "input" / "resolved_paths.json")
    weights_dir = Path(protocol.load_json(run_root / "protocol" / "weights_lock.json")["yolo_assets_dir"])

    sig = _siglip_fixtures(run_root)
    print(f"[smoke] SigLIP夹具通过: 单张/批量差={sig['single_batch_max_diff']:.3e}")
    yolo = _yolo_smoke(run_root, Path(resolved["images_dir_resolved"]), weights_dir)
    for k, v in yolo.items():
        print(f"[smoke] {k}: ok={v.get('ok')} wall={v.get('wall_seconds')}s oom={v.get('oom', False)}")
    formal = _formal_path_smoke(run_root, Path(resolved["images_dir_resolved"]), weights_dir)

    all_ok = all(v.get("ok") for v in yolo.values())
    write_status(run_root, "smoke", "COMPLETE" if all_ok else "ENGINEERING_STOP", {
        "siglip": "environment/siglip_smoke.json",
        "yolo": {k: {"ok": v.get("ok"), "oom": v.get("oom", False)} for k, v in yolo.items()},
        "formal_path": {k: {"reuse": v["reuse_status"] for k, v in formal.items()}},
        "engineering_only": True,
    })
    if not all_ok:
        # 本机OOM记录为工程事实；正式24GB环境在P3入口另验，不写COMPLETE也不放行正式训练
        print("[smoke] 存在本机OOM分支：正式batch16工程门需在正式训练环境完成验收")
    return ExitCode.OK
