"""独立离线预测与官方JSON入口（交接版第12节）。

只接收图片目录/显式清单、候选包（candidate_manifest.json）、输出位置；
不接收来源ID、训练标签或测试答案。输出 scores.jsonl 与 submission.json，
并复用 scripts/school_selection/official_json.py 严格校验（整数0/1，
拒绝bool/浮点/重复/缺失/额外文件名）。离线运行：local_files_only，无下载。

R7 合同：预期名单来自独立输入清单（非行自证）；重复basename拒绝；scores全有限；
包内资产相对路径+逐文件SHA256核验；外部SigLIP权重以sha256绑定；检测分支逐seed名单校验。
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from . import protocol
from .protocol import ProtocolError, dump_json


def _load_package(package: Path) -> tuple[dict, Path]:
    p = Path(package)
    if p.is_dir():
        p = p / "candidate_manifest.json"
    if not p.exists():
        raise ProtocolError(f"候选包清单不存在: {p}")
    manifest = protocol.load_json(p)
    pkg_dir = p.parent
    if int(manifest.get("package_format_version", 0)) != 2:
        raise ProtocolError(f"不支持的包格式版本: {manifest.get('package_format_version')}")
    assets = manifest.get("assets") or []
    if not assets:
        raise ProtocolError("候选包无资产清单")
    for a in assets:
        fp = pkg_dir / a["path"]
        if not fp.exists():
            raise ProtocolError(f"包资产缺失: {a['path']}")
        if protocol.sha256_file(fp) != a["sha256"]:
            raise ProtocolError(f"包资产SHA256不符: {a['path']}")
    return manifest, pkg_dir


def _asset(manifest: dict, role: str) -> list[dict]:
    return [a for a in manifest["assets"] if a["role"] == role]


def _iter_images(images: Path) -> list[Path]:
    if images.is_file():
        names = [ln.strip() for ln in images.read_text(encoding="utf-8").splitlines() if ln.strip()]
        base = images.parent
        out = []
        for n in names:
            q = Path(n)
            out.append(q if q.is_absolute() else base / q)
        return out
    if images.is_dir():
        return sorted(p for p in images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    raise ProtocolError(f"--images 不存在: {images}")


def _verify_siglip(manifest: dict, override_dir: str | None = None) -> Path:
    """核验外部SigLIP权重目录。

    R7/清单第6项：包内 `siglip_local_dir` 只是构建机路径提示，目标机可经
    `--siglip-dir` 重映射（Windows→Linux）；无论走哪条路径，都按包内绑定的
    逐文件SHA256核验（`siglip_files`，来自 weights_lock）。
    """
    weights_dir = Path(override_dir) if override_dir else Path(manifest["siglip_local_dir"])
    protocol.assert_path_allowed(weights_dir)
    if not weights_dir.exists():
        raise ProtocolError(f"SigLIP 本地权重目录不存在: {weights_dir}（可用 --siglip-dir 重映射）")
    files = manifest.get("siglip_files")
    if files:
        for rel, meta in sorted(files.items()):
            fp = weights_dir / rel
            if not fp.exists():
                raise ProtocolError(f"SigLIP 权重文件缺失: {rel}")
            if protocol.sha256_file(fp) != meta["sha256"]:
                raise ProtocolError(f"SigLIP 权重文件SHA256不符: {rel}")
    else:
        expected = manifest.get("siglip_model_sha256")
        if expected:
            actual = protocol.sha256_file(weights_dir / "model.safetensors")
            if actual != expected:
                raise ProtocolError("SigLIP model.safetensors SHA256 与包内绑定不符")
    return weights_dir


def _predict_classifier(manifest: dict, pkg_dir: Path, images: list[Path],
                        out_dir: Path, expected_names: list[str],
                        siglip_dir: str | None = None) -> None:
    import numpy as np
    import torch

    from . import semantic

    head_assets = _asset(manifest, "head")
    if len(head_assets) != 1:
        raise ProtocolError(f"分类包头资产数不为1: {len(head_assets)}")
    head = protocol.load_json(pkg_dir / head_assets[0]["path"])
    weights_dir = _verify_siglip(manifest, siglip_dir)
    model = semantic.load_model(weights_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    text = _text_embeddings(weights_dir)
    mean = np.array(head["scaler"]["mean"], dtype=np.float64)
    scale = np.array(head["scaler"]["scale"], dtype=np.float64)
    coef = np.array(head["coef"][0], dtype=np.float64)
    intercept = float(head["intercept"][0])
    thr = float(manifest["threshold"])
    branch = head["branch"]
    if branch not in ("S8", "S16"):
        raise ProtocolError(f"包头分支异常: {branch}")

    rows = []
    batch = 8
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        tensors = []
        for p in chunk:
            from PIL import Image

            with Image.open(p) as im:
                ts, _ = semantic.image_to_views(im)
            tensors.extend(ts)
        feats = semantic._l2(semantic._forward_images(model, tensors, device)).reshape(len(chunk), 5, -1)
        # 数值合同（COSINE_NUMERIC_CONTRACT）：与提取/重建/头一致——F64 einsum→唯一量化点cast FP32，
        # 下游（scaler/coef）一律以该FP32权威值升精度消费；禁止旁路量化直接进头。
        cos = (feats.astype(np.float64) @ text.T).astype(np.float32).astype(np.float64)  # [B,5,8]
        x = cos[:, 0, :] if branch == "S8" else np.concatenate(
            [cos[:, 0, :], np.max(cos[:, 1:5, :], axis=1)], axis=1)
        z = (x - mean) / scale
        s = 1.0 / (1.0 + np.exp(-(z @ coef + intercept)))
        if not np.all(np.isfinite(s)):
            raise ProtocolError("分类分数出现非有限")
        rows.extend((p.name, float(v)) for p, v in zip(chunk, s))
    _write_outputs(rows, thr, out_dir, expected_names)


def _text_embeddings(weights_dir: Path):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(str(weights_dir), torch_dtype=torch.float32,
                                      attn_implementation="eager", local_files_only=True)
    model.eval()
    processor = AutoProcessor.from_pretrained(str(weights_dir), local_files_only=True)
    enc = processor.tokenizer(list(protocol.PROMPTS), padding="max_length", max_length=64,
                              truncation=True, return_tensors="pt")
    with torch.no_grad():
        out = model.get_text_features(input_ids=enc["input_ids"],
                                      attention_mask=enc.get("attention_mask"))
    t = torch.nn.functional.normalize(out.float(), dim=-1).numpy().astype(np.float64)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return t


def _predict_detector(manifest: dict, pkg_dir: Path, images: list[Path],
                      out_dir: Path, expected_names: list[str]) -> None:
    import torch
    from ultralytics import YOLO
    from .detector_worker import _predict_named_batches

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    inf = protocol.DETECTOR_INFERENCE
    thr = float(manifest["threshold"])
    weight_assets = _asset(manifest, "detector_weights")
    if len(weight_assets) != 3:
        raise ProtocolError(f"检测包权重资产数不为3: {len(weight_assets)}")
    if sorted(a.get("seed") for a in weight_assets) != sorted(protocol.SEEDS):
        raise ProtocolError("检测包seed集合与协议不符")
    per_seed = []
    for a in sorted(weight_assets, key=lambda x: x["seed"]):
        model = YOLO(str(pkg_dir / a["path"]))
        res = _predict_named_batches(model, images, imgsz=inf["imgsz"], half=False,
                            conf=inf["conf"], iou=inf["iou"], max_det=inf["max_det"],
                            augment=False, rect=False, batch=inf["batch"], device=0,
                            verbose=False)
        scores = {}
        names = None
        for r in res:
            name = Path(r.path).name
            if names is None:
                names = r.names
            fire_id = next((cid for cid, cn in names.items() if cn == "fire"), None)
            if fire_id is None:
                raise ProtocolError("模型类别名中无 fire")
            confs = []
            if r.boxes is not None and len(r.boxes):
                cls = r.boxes.cls.cpu().numpy()
                cf = r.boxes.conf.cpu().numpy()
                confs = [float(c) for c, k in zip(cf, cls) if int(k) == fire_id]
            if any((not math.isfinite(c)) for c in confs):
                raise ProtocolError(f"检测分数出现非有限: {name}")
            scores[name] = max(confs) if confs else 0.0
        if set(scores) != set(expected_names):
            missing3 = sorted(set(expected_names) - set(scores))[:3]
            raise ProtocolError(
                f"seed{a['seed']} 评分名单不符（缺 {len(set(expected_names) - set(scores))} 项: {missing3}）")
        per_seed.append(scores)
        del model
    rows = [(fn, float(sum(d[fn] for d in per_seed) / len(per_seed))) for fn in sorted(per_seed[0].keys())]
    _write_outputs(rows, thr, out_dir, expected_names)


def _write_outputs(rows: list[tuple[str, float]], threshold: float, out_dir: Path,
                   expected_names: list[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = [n for n, _ in rows]
    if len(names) != len(set(names)):
        raise ProtocolError("评分行存在重复文件名")
    if set(names) != set(expected_names):
        raise ProtocolError(
            f"评分名单与输入清单不符: rows={len(names)} expected={len(expected_names)}")
    if any(not math.isfinite(float(s)) for _, s in rows):
        raise ProtocolError("评分含非有限值")
    submission = {}
    with open(out_dir / "scores.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for name, s in rows:
            v = 1 if float(s) >= threshold else 0
            f.write(json.dumps({"file_name": name, "score": repr(float(s)),
                                "final_label": v}) + "\n")
            submission[name] = v
    with open(out_dir / "submission.json", "w", encoding="utf-8") as f:
        json.dump(submission, f, ensure_ascii=False, indent=1)
    # 严格校验（复用现有官方JSON校验器；预期名单来自独立输入清单）
    sys.path.insert(0, str(protocol.PROJECT_ROOT))
    from scripts.school_selection.official_json import read_submission, validate_submission

    sub = read_submission(out_dir / "submission.json")
    validate_submission(sub, list(expected_names))


def run_predict(images: Path, package: Path, output_dir: Path,
                siglip_dir: str | None = None) -> int:
    protocol.assert_path_allowed(images)
    manifest, pkg_dir = _load_package(package)
    imgs = _iter_images(images)
    if not imgs:
        raise ProtocolError("图片清单为空")
    expected_names = [p.name for p in imgs]
    if len(expected_names) != len(set(expected_names)):
        counts: dict[str, int] = {}
        for n in expected_names:
            counts[n] = counts.get(n, 0) + 1
        dups = sorted(n for n, c in counts.items() if c > 1)[:3]
        raise ProtocolError(f"输入清单存在重复文件名: {dups}")
    missing = [str(p) for p in imgs if not p.exists()]
    if missing:
        raise ProtocolError(f"输入图片缺失 {len(missing)} 项: {missing[:3]}")
    if manifest["model_kind"] == "classifier":
        _predict_classifier(manifest, pkg_dir, imgs, output_dir, expected_names, siglip_dir)
    else:
        _predict_detector(manifest, pkg_dir, imgs, output_dir, expected_names)
    dump_json({"n_images": len(imgs), "model_kind": manifest["model_kind"],
               "branch": manifest["branch"], "package_dir": str(pkg_dir)},
              output_dir / "predict_meta.json")
    print(f"[predict] COMPLETE {len(imgs)}图 → {output_dir}")
    return 0
