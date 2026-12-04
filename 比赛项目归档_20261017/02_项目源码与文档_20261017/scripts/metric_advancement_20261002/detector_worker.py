"""独立进程检测训练/评分 worker（交接版第6.3、8节）。

- 训练前核验（PROTOCOL_INPUT_VERIFY_FAIL）：初始权重SHA、成员图片/标签SHA、train.txt SHA；
  save_dir 必须等于合同 expected_save_dir（tasks/<task_id>/train），否则 SAVE_DIR_CONTRACT_FAIL。
- ControlledDetectionTrainer 阻断 8.4.78 三处静默行为：
  1) 首epoch OOM 自动减batch重建管线（preprocess_batch 钩子强制 _oom_retries=3 → 直接 raise）；
  2) NaN 恢复（覆盖 _handle_nan_recovery → 异常）；
  3) EMA 非有限静默跳过保存（on_model_save 回调 → 异常）。
- 每epoch记录 batch/accumulate/优化器/lr/精度/真实optimizer.step次数/loss/tloss；偏离协议 ENGINEERING_STOP。
- last.pt 以 FP16 序列化 EMA（8.4.78 save_model .half()）；评分加载后显式 float32。
- 本文件在 import torch 前固定确定性环境变量。
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent


def _named_pil_sources(paths):
    """Match Ultralytics list decoding while retaining names lost by exif_transpose."""
    from PIL import Image, ImageOps

    paths = [Path(p) for p in paths]
    if len({p.name for p in paths}) != len(paths):
        raise RuntimeError("检测输入包含重复文件名")
    images = []
    for p in paths:
        with Image.open(p) as source:
            image = ImageOps.exif_transpose(source)
            image.load()
        image.filename = str(p)
        images.append(image)
    return images


def _predict_named_batches(model, paths, *, batch, **kwargs):
    """PIL loader ignores batch; explicitly enforce batch size and identity order."""
    paths = [Path(p) for p in paths]
    if not isinstance(batch, int) or batch < 1:
        raise RuntimeError("检测推理batch必须为正整数")
    if len({p.name for p in paths}) != len(paths):
        raise RuntimeError("检测输入包含重复文件名")
    for start in range(0, len(paths), batch):
        chunk = paths[start:start + batch]
        count = 0
        for result in model.predict(source=_named_pil_sources(chunk), batch=batch, stream=True, **kwargs):
            if count >= len(chunk) or Path(result.path).name != chunk[count].name:
                raise RuntimeError("检测推理结果顺序/文件名与输入分批名单不一致")
            count += 1
            yield result
        if count != len(chunk):
            raise RuntimeError("检测推理结果数与输入分批数不一致")
        print(f"[detector-batch] returned={count} configured={batch}", flush=True)


def _sha256_file(p: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            c = f.read(chunk)
            if not c:
                break
            h.update(c)
    return h.hexdigest()


def _normc(p) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


def _verify_inputs(spec: dict) -> dict:
    """训练前核验：初始权重SHA、成员图片SHA、成员派生标签SHA、train.txt SHA。

    以 prepare 全量SHA清单为权威；任一不符即停止（不训练、不覆盖现场）。
    """
    problems: list[str] = []
    ip = Path(spec["initial_weights"])
    if not ip.exists() or _sha256_file(ip) != spec["initial_weights_sha256"]:
        problems.append(f"initial_weights:{ip.name}")
    members = spec.get("members") or {}
    if not members:
        problems.append("members_empty")
    images_dir = Path(spec["images_dir"])
    labels_dir = Path(spec["labels_dir"])
    n_img = n_lab = 0
    for f in sorted(members):
        if problems:
            break
        rec = members[f]
        p = images_dir / f
        if not p.exists() or _sha256_file(p) != rec["image_sha256"]:
            problems.append(f"image:{f}")
            break
        n_img += 1
        lp = labels_dir / (Path(f).stem + ".txt")
        if not lp.exists() or _sha256_file(lp) != rec["label_sha256"]:
            problems.append(f"label:{f}")
            break
        n_lab += 1
    tt = Path(spec["train_txt"])
    if not tt.exists() or _sha256_file(tt) != spec["train_txt_sha256"]:
        problems.append("train_txt")
    if problems:
        raise RuntimeError(f"PROTOCOL_INPUT_VERIFY_FAIL: {problems[:5]}")
    return {
        "n_members": len(members), "n_images_verified": n_img, "n_labels_verified": n_lab,
        "images_dir": str(images_dir), "labels_dir": str(labels_dir),
        "train_txt": str(tt), "train_txt_sha256": spec["train_txt_sha256"],
        "initial_weights": str(ip), "initial_weights_sha256": spec["initial_weights_sha256"],
    }


def build_trainer(spec: dict):
    """构建受控 trainer；必须在使用方进程内调用。"""
    import numpy as np
    import torch
    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import LOGGER

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    class ProtocolViolation(RuntimeError):
        pass

    class ControlledDetectionTrainer(DetectionTrainer):
        def preprocess_batch(self, batch):
            # 8.4.78 在 _do_train 内重置 _oom_retries=0；此处每 batch 前强制=3，
            # 使 OOM 异常走 trainer.py:480 的 raise 分支：不减batch、不重建、不重试。
            self._oom_retries = 3
            return super().preprocess_batch(batch)

        def _handle_nan_recovery(self, epoch):
            # 无NaN时保持原语义返回False；仅在检测到非有限loss/fitness时按协议直接终止
            import numpy as _np

            loss_nan = self.loss is not None and not self.loss.isfinite()
            fitness_nan = self.fitness is not None and not _np.isfinite(self.fitness)
            if not (loss_nan or fitness_nan):
                return False
            raise ProtocolViolation(
                "PROTOCOL_NAN_STOP: 非有限loss/fitness，按协议直接终止（不加载last、不回滚）"
            )

    inject = spec.get("inject")
    records: dict = {"epochs": [], "violations": []}
    step_counter = {"n": 0}

    trainer = ControlledDetectionTrainer(overrides=spec["overrides"])

    def _wrap_optimizer(tr):
        # 记录真实 optimizer.step 次数（on_train_start 时 optimizer 已创建）
        opt = tr.optimizer
        if opt is None or getattr(opt, "_protocol_step_wrapped", False):
            return
        orig_step = opt.step

        def step(*a, **k):
            step_counter["n"] += 1
            return orig_step(*a, **k)

        opt.step = step
        opt._protocol_step_wrapped = True

    def _on_train_epoch_end(tr):
        import torch as _t

        opt = tr.optimizer
        loss_val = None
        if tr.loss is not None:
            loss_val = float(tr.loss.detach().cpu()) if hasattr(tr.loss, "detach") else float(tr.loss)
        tloss_val = None
        if getattr(tr, "tloss", None) is not None:
            try:
                tloss_val = [float(x) for x in tr.tloss.detach().cpu().ravel()]
            except Exception:  # noqa: BLE001
                tloss_val = None
        rec = {
            "epoch": int(tr.epoch),
            "batch_size": int(tr.batch_size),
            "accumulate": int(tr.accumulate),
            "optimizer_class": type(opt).__name__ if opt is not None else None,
            "optimizer_betas": [list(map(float, g.get("betas", ()))) for g in opt.param_groups] if opt is not None else None,
            "lr_groups": [float(g["lr"]) for g in opt.param_groups] if opt is not None else None,
            "weight_decay_groups": [float(g["weight_decay"]) for g in opt.param_groups] if opt is not None else None,
            "scaler_enabled": bool(getattr(tr.scaler, "is_enabled", lambda: False)()),
            "amp": bool(tr.args.amp),
            "nb_train_batches": int(len(tr.train_loader)),
            "model_dtype": str(next(tr.model.parameters()).dtype),
            "optimizer_steps_cumulative": step_counter["n"],
            "loss": loss_val,
            "tloss": tloss_val,
            "fitness": float(tr.fitness) if tr.fitness is not None else None,
        }
        records["epochs"].append(rec)
        # 协议检查
        if rec["batch_size"] != int(spec["overrides"]["batch"]):
            records["violations"].append({"epoch": rec["epoch"], "kind": "batch_drift", "detail": rec["batch_size"]})
        if rec["amp"]:
            records["violations"].append({"epoch": rec["epoch"], "kind": "amp_on"})
        if rec["scaler_enabled"]:
            records["violations"].append({"epoch": rec["epoch"], "kind": "scaler_enabled"})
        if rec["optimizer_class"] != "AdamW":
            records["violations"].append({"epoch": rec["epoch"], "kind": "optimizer_not_adamw",
                                          "detail": rec["optimizer_class"]})
        for betas in (rec["optimizer_betas"] or []):
            if len(betas) == 2 and (abs(betas[0] - 0.9) > 1e-12 or abs(betas[1] - 0.999) > 1e-12):
                records["violations"].append({"epoch": rec["epoch"], "kind": "beta_drift", "detail": betas})
        if loss_val is not None and not math.isfinite(loss_val):
            records["violations"].append({"epoch": rec["epoch"], "kind": "loss_nonfinite", "detail": loss_val})
        if len(records["violations"]) > 0:
            raise ProtocolViolation(f"PROTOCOL_DRIFT: {records['violations'][-1]}")

    def _on_model_save(tr):
        import torch as _t

        ema = tr.ema.ema if tr.ema is not None else None
        if ema is None:
            return
        bad = [k for k, v in ema.state_dict().items()
               if isinstance(v, _t.Tensor) and v.is_floating_point() and not _t.isfinite(v.float()).all()]
        if bad:
            raise ProtocolViolation(f"PROTOCOL_EMA_NONFINITE: {bad[:5]}")

    trainer.add_callback("on_train_start", _wrap_optimizer)
    trainer.add_callback("on_train_epoch_end", _on_train_epoch_end)
    trainer.add_callback("on_model_save", _on_model_save)

    # 故障注入（仅工程冒烟）：在 setup 完成后代理 scaler.scale，使 backward 抛出真实 OOM
    if inject == "oom":
        def _inject_oom(tr):
            import torch as _t

            class _Boom:
                def __init__(self, t):
                    self._t = t

                def backward(self, *a, **k):
                    raise _t.cuda.OutOfMemoryError("CUDA out of memory INJECTED_FOR_SMOKE")

                def __getattr__(self, n):
                    return getattr(self._t, n)

            orig_scale = tr.scaler.scale
            tr.scaler.scale = lambda t: _Boom(orig_scale(t))
        trainer.add_callback("on_pretrain_routine_end", _inject_oom)
    elif inject == "nan":
        # 8.4.78 训练损失由 self.model(batch) 返回；BaseModel.loss 内部还会以张量再调 forward，
        # 故仅对 dict 批次（训练损失路径）注入非有限，张量前向路径直接透传。
        def _inject_nan(tr):
            orig_forward = tr.model.forward

            def fwd(x, *a, **k):
                out = orig_forward(x, *a, **k)
                if isinstance(x, dict) and isinstance(out, tuple) and len(out) == 2:
                    loss, items = out
                    if loss is not None:
                        loss = loss * 1.0 + float("nan")
                    return loss, items
                return out
            tr.model.forward = fwd
        trainer.add_callback("on_pretrain_routine_end", _inject_nan)

    return trainer, records


def cmd_train(spec: dict) -> int:
    t0 = time.time()
    records = {"epochs": [], "violations": []}
    verification = None
    try:
        verification = _verify_inputs(spec)
        trainer, records = build_trainer(spec)
        trainer.train()
    except Exception as e:  # noqa: BLE001
        fail = {
            "task_id": spec["task_id"],
            "error_type": type(e).__name__,
            "message": str(e)[:500],
            "records": records,
            "verification": verification,
            "wall_seconds": round(time.time() - t0, 3),
        }
        out = Path(spec["run_dir"]) / "train_failed.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(fail, ensure_ascii=False, indent=1), encoding="utf-8")
        raise

    save_dir = Path(trainer.save_dir)
    if _normc(save_dir) != _normc(spec["expected_save_dir"]):
        raise RuntimeError(
            f"SAVE_DIR_CONTRACT_FAIL: 实际 {save_dir} != 合同 {spec['expected_save_dir']}"
        )
    last_pt = save_dir / "weights" / "last.pt"
    best_pt = save_dir / "weights" / "best.pt"
    if not last_pt.exists():
        raise RuntimeError(f"last.pt 不存在: {last_pt}")
    results_csv = save_dir / "results.csv"
    epochs_done = 0
    if results_csv.exists():
        with open(results_csv, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        epochs_done = len(rows)
    if epochs_done != int(spec["overrides"]["epochs"]):
        raise RuntimeError(f"完成epoch数 {epochs_done} != 协议 {spec['overrides']['epochs']}")
    if len(records["epochs"]) != epochs_done:
        raise RuntimeError(f"epoch记录数 {len(records['epochs'])} != results.csv {epochs_done}")
    steps_total = records["epochs"][-1]["optimizer_steps_cumulative"]
    if steps_total <= 0:
        raise RuntimeError("optimizer 从未执行 step（PROTOCOL_ZERO_STEP）")

    import torch
    import ultralytics

    ck = torch.load(last_pt, map_location="cpu", weights_only=False)
    epoch_in_ck = int(ck.get("epoch", -1))
    ema_sd = ck.get("ema")
    nonfinite = []
    if ema_sd is not None:
        sd = ema_sd.float().state_dict() if hasattr(ema_sd, "float") else ema_sd
        for k, v in sd.items():
            if hasattr(v, "is_floating_point") and v.is_floating_point() and not torch.isfinite(v.float()).all():
                nonfinite.append(k)
    if nonfinite:
        raise RuntimeError(f"last.pt EMA 含非有限张量: {nonfinite[:5]}")
    if records["violations"]:
        raise RuntimeError(f"协议漂移记录: {records['violations'][:5]}")

    manifest = {
        "task_id": spec["task_id"],
        "arch": spec["arch"],
        "seed": spec["seed"],
        "initial_weights": spec["initial_weights"],
        "initial_weights_sha256": spec["initial_weights_sha256"],
        "overrides": spec["overrides"],
        "train_members_n": spec["train_members_n"],
        "val_members_n": spec["val_members_n"],
        "train_members_sha256": {f: v["image_sha256"] for f, v in (spec.get("members") or {}).items()},
        "member_verification": verification,
        "train_txt": spec.get("train_txt"),
        "train_txt_sha256": spec.get("train_txt_sha256"),
        "frozen_protocol_sha256": spec.get("frozen_protocol_sha256"),
        "save_dir": str(save_dir),
        "expected_save_dir": spec["expected_save_dir"],
        "last_pt_sha256": _sha256_file(last_pt),
        "best_pt_exists": best_pt.exists(),
        "best_pt_note": "仅历史保留，不用于选择",
        "epochs_done": epochs_done,
        "epoch_in_last_checkpoint": epoch_in_ck,
        "optimizer_steps_total": steps_total,
        "ema_saved_dtype_note": "8.4.78 save_model 将EMA以half()序列化；评分端显式float32计算",
        "epoch_records": records["epochs"],
        "violations": records["violations"],
        "wall_seconds": round(time.time() - t0, 3),
        "worker_module_sha256": _sha256_file(Path(__file__)),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "ultralytics_version": getattr(ultralytics, "__version__", "unknown"),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    out = Path(spec["run_dir"]) / "train_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[worker-train] COMPLETE {spec['task_id']} last.pt_sha={manifest['last_pt_sha256'][:12]} "
          f"steps={steps_total}")
    return 0


def cmd_score(spec: dict) -> int:
    """评分：只读图片与名字；last.pt 显式 float32；固定推理参数。"""
    import numpy as np
    import torch
    from ultralytics import YOLO

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    last_pt = Path(spec["last_pt"])
    inf = spec["inference"]
    model = YOLO(str(last_pt))
    # FP32：half=False；rect=False 固定方形letterbox
    results = _predict_named_batches(
        model, spec["score_images"],
        imgsz=inf["imgsz"],
        half=inf["half"],
        conf=inf["conf"],
        iou=inf["iou"],
        max_det=inf["max_det"],
        augment=inf["augment"],
        rect=inf["rect"],
        batch=inf["batch"],
        device=spec.get("device", 0),
        verbose=False,
    )
    rows = []
    names = None
    for r in results:
        name = Path(r.path).name
        if names is None:
            names = r.names
        fire_id = None
        for cid, cname in (names or {}).items():
            if cname == "fire":
                fire_id = cid
        confs = []
        if r.boxes is not None and len(r.boxes):
            cls = r.boxes.cls.cpu().numpy()
            cf = r.boxes.conf.cpu().numpy()
            if fire_id is not None:
                confs = [float(c) for c, k in zip(cf, cls) if int(k) == fire_id]
            else:
                raise RuntimeError("模型类别名中无 fire")
        rows.append((name, max(confs) if confs else 0.0))
    out = Path(spec["run_dir"]) / "scores_raw.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "score"])
        for name, s in rows:
            w.writerow([name, repr(float(s))])
    if len(rows) != len(spec["score_images"]):
        raise RuntimeError(f"评分行数 {len(rows)} != 请求 {len(spec['score_images'])}")
    print(f"[worker-score] COMPLETE {spec['task_id']} n={len(rows)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--mode", choices=["train", "score"], required=True)
    args = ap.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    return cmd_train(spec) if args.mode == "train" else cmd_score(spec)


if __name__ == "__main__":
    sys.exit(main())
