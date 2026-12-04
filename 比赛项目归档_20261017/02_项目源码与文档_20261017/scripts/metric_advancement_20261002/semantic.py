"""P2 语义预处理与特征合同（交接版第7节）。

视图：EXIF转置→RGB→V0完整画面＋四角60%视图（PIL右/下边界排除约定）。
每视图 r=min(384/w,384/h) 双线性缩放，floor(w*r+0.5) 尺寸1..384，居中补边(128,128,128)，
奇数余量放右/下。张量 NCHW float32 (RGB/255-0.5)/0.5。禁止中心裁剪/二次缩放/增强。
模型：固定revision本地包，AutoModel/AutoProcessor，local_files_only=True，eager、FP32、eval。
分别 get_image_features / get_text_features，各自L2归一化后计算cosine。
S8=X[:,V0,:]；S16=concat(X[:,V0,:], max(X[:,V1:V5,:],axis=view))。
单张/批量cosine最大差≤1e-4；embedding非有限或范数0立即停止。
"""

from __future__ import annotations

import os

# 必须在任何 torch/numpy import 之前设置
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import json
import math
from pathlib import Path

import numpy as np

from . import protocol
from .protocol import NonFiniteError, ProtocolError, dump_json, require_stage, sha256_file

TARGET = 384
PAD = (128, 128, 128)
VIEW_NAMES = ["V0", "V1", "V2", "V3", "V4"]


def _module_sha256() -> str:
    return sha256_file(Path(__file__))


def _pillow_version() -> str:
    import PIL

    return str(PIL.__version__)


def _numpy_version() -> str:
    return str(np.__version__)


# ---------------------------------------------------------------------------
# 预处理（唯一路径；不使用 AutoProcessor 的图像管线）
# ---------------------------------------------------------------------------


def exif_correct_rgb(pil_img):
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(pil_img)
    if im.mode != "RGB":
        im = im.convert("RGB")
    return im


def view_boxes(w: int, h: int) -> dict[str, tuple[int, int, int, int]]:
    """返回各视图的 PIL 裁剪盒 (left, upper, right, lower)，右/下边界排除。"""
    cw = max(1, math.ceil(0.6 * w))
    ch = max(1, math.ceil(0.6 * h))
    return {
        "V0": (0, 0, w, h),
        "V1": (0, 0, cw, ch),
        "V2": (w - cw, 0, w, ch),
        "V3": (0, h - ch, cw, h),
        "V4": (w - cw, h - ch, w, h),
    }


def render_view(im, box: tuple[int, int, int, int]):
    """按合同缩放并补边到384×384。"""
    from PIL import Image

    left, upper, right, lower = box
    crop = im.crop((left, upper, right, lower))
    w, h = crop.size
    r = min(TARGET / w, TARGET / h)
    nw = int(math.floor(w * r + 0.5))
    nh = int(math.floor(h * r + 0.5))
    nw = min(max(nw, 1), TARGET)
    nh = min(max(nh, 1), TARGET)
    scaled = crop.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (TARGET, TARGET), PAD)
    left_pad = (TARGET - nw) // 2
    top_pad = (TARGET - nh) // 2
    canvas.paste(scaled, (left_pad, top_pad))
    return canvas


def view_to_tensor(canvas) -> np.ndarray:
    """CHW float32 (RGB/255-0.5)/0.5；批处理栈为NCHW。"""
    arr = np.asarray(canvas, dtype=np.float32)  # HWC, RGB
    arr = (arr / 255.0 - 0.5) / 0.5
    return np.transpose(arr, (2, 0, 1)).copy()  # CHW


def image_to_views(pil_img) -> tuple[list, dict]:
    im = exif_correct_rgb(pil_img)
    w, h = im.size
    boxes = view_boxes(w, h)
    tensors = []
    coords = {}
    for name in VIEW_NAMES:
        canvas = render_view(im, boxes[name])
        tensors.append(view_to_tensor(canvas))
        coords[name] = list(boxes[name])
    return tensors, {"corrected_size": [w, h], "view_boxes": coords}


def load_image_views(path: Path) -> tuple[list, dict]:
    from PIL import Image

    with Image.open(path) as im:
        return image_to_views(im)


# ---------------------------------------------------------------------------
# 文本特征
# ---------------------------------------------------------------------------


def encode_texts(weights_dir: Path):
    """返回 (input_ids, attention_mask, text_embeddings[8,d] L2归一化, tokenizer meta)。"""
    import torch
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(
        str(weights_dir), torch_dtype=torch.float32, attn_implementation="eager", local_files_only=True
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(str(weights_dir), local_files_only=True)
    tok = processor.tokenizer

    enc = tok(
        list(protocol.PROMPTS),
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        out = model.get_text_features(
            input_ids=enc["input_ids"],
            attention_mask=enc.get("attention_mask"),
        )
    t = torch.nn.functional.normalize(out.float(), dim=-1)
    meta = {
        "tokenizer_class": type(tok).__name__,
        "padding": "max_length",
        "max_length": 64,
        "truncation": True,
        "prompts_sha256": [protocol.sha256_text(p) for p in protocol.PROMPTS],
        "input_ids": enc["input_ids"].tolist(),
        "attention_mask": enc["attention_mask"].tolist() if "attention_mask" in enc else None,
    }
    return enc, t.numpy().astype(np.float32), meta, model, processor


# ---------------------------------------------------------------------------
# 模型加载与提取
# ---------------------------------------------------------------------------


def _set_deterministic_flags() -> None:
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:  # noqa: BLE001
        pass


def load_model(weights_dir: Path):
    import torch
    from transformers import AutoModel

    _set_deterministic_flags()
    model = AutoModel.from_pretrained(
        str(weights_dir), torch_dtype=torch.float32, attn_implementation="eager", local_files_only=True
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = model.config
    if getattr(cfg, "model_type", None) != "siglip":
        raise ProtocolError(f"model_type 不是 siglip: {cfg.model_type}")
    return model


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(n == 0) or not np.all(np.isfinite(n)):
        raise NonFiniteError("embedding 范数为0或非有限，停止")
    y = x / n
    if not np.all(np.isfinite(y)):
        raise NonFiniteError("归一化后出现非有限数")
    return y.astype(np.float32)


def _forward_images(model, batch_tensors, device) -> np.ndarray:
    import torch

    x = torch.from_numpy(np.stack(batch_tensors)).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        feats = model.get_image_features(pixel_values=x)
    feats = feats.float().cpu().numpy()
    return feats


def extract_run(run_root: Path, *, weights_dir: Path | None = None, batch_size: int = 8) -> dict:
    """5500个视图一次提取；有效缓存哈希全对才复用。冻结后执行并绑定冻结seal。"""
    run_root = Path(run_root)
    require_stage(run_root, "freeze")
    frozen_sha = sha256_file(run_root / "protocol" / "frozen_protocol.json")
    sem_dir = run_root / "semantic"
    sem_dir.mkdir(parents=True, exist_ok=True)

    resolved = protocol.load_json(run_root / "input" / "resolved_paths.json")
    images_dir = Path(resolved["images_dir_resolved"])
    mapping = protocol.load_json(run_root / "input" / "input_mapping.json")
    file_names = mapping["file_name"]

    if weights_dir is None:
        weights_dir = Path(f"F:/AI/fire_project/models/siglip2-base-patch16-384_{protocol.SIGLIP_REVISION[:8]}_20261002")
    protocol.assert_path_allowed(weights_dir)
    if not weights_dir.exists():
        raise ProtocolError(f"SigLIP2 本地权重目录不存在: {weights_dir}")

    model_hash = sha256_file(weights_dir / "model.safetensors")
    member_sha = {fn: sha256_file(images_dir / fn) for fn in file_names}

    # ---- 缓存核验（R4：模型/成员/顺序/批次/代码身份/预处理身份/数值合同/逐输出SHA/有限性） ----
    emb_path = sem_dir / "image_embeddings.npy"
    meta_path = sem_dir / "extraction_meta.json"
    output_paths = {
        "image_embeddings": emb_path,
        "text_embeddings": sem_dir / "text_embeddings.npy",
        "view_cosines": sem_dir / "view_cosines.npy",
        "text_input_ids": sem_dir / "text_input_ids.npy",
        "view_coords_all": sem_dir / "view_coords_all.json",
        "single_batch_gate": sem_dir / "single_batch_gate.json",
    }
    if emb_path.exists() and meta_path.exists():
        meta = protocol.load_json(meta_path)
        problems: list[str] = []
        if meta.get("model_sha256") != model_hash:
            problems.append("model_sha256")
        if meta.get("members_sha256") != member_sha:
            problems.append("members_sha256")
        if meta.get("file_order") != file_names:
            problems.append("file_order")
        if meta.get("batch_sizes") not in ([8], [4], [2], [1]):
            problems.append("batch_sizes")
        if meta.get("code_sha256") != _module_sha256():
            problems.append("code_sha256(semantic.py已变更)")
        if meta.get("pillow_version") != _pillow_version():
            problems.append(f"pillow_version({meta.get('pillow_version')}->{_pillow_version()})")
        if meta.get("numpy_version") != _numpy_version():
            problems.append("numpy_version")
        if meta.get("cosine_numeric_contract") != protocol.COSINE_NUMERIC_CONTRACT:
            problems.append("cosine_numeric_contract")
        if meta.get("frozen_protocol_sha256") != frozen_sha:
            problems.append("frozen_protocol_sha256(非当前seal)")
        saved_sha = meta.get("outputs_sha256") or {}
        for key, p in output_paths.items():
            if not p.exists():
                problems.append(f"missing:{key}")
            elif saved_sha.get(key) != sha256_file(p):
                problems.append(f"sha:{key}")
        if problems:
            raise ProtocolError(f"语义缓存存在但核验失败 {problems}；停止，不覆盖")
        emb = np.load(emb_path)
        te = np.load(output_paths["text_embeddings"])
        vc = np.load(output_paths["view_cosines"])
        ti = np.load(output_paths["text_input_ids"])
        if emb.shape != (1100, 5, int(meta["dim"])):
            problems.append(f"emb_shape:{emb.shape}")
        if te.shape != (8, int(meta["dim"])):
            problems.append(f"text_shape:{te.shape}")
        if vc.shape != (1100, 5, 8) or ti.shape != (8, 64):
            problems.append(f"cosine/input_ids_shape:{vc.shape},{ti.shape}")
        if not (np.all(np.isfinite(emb)) and np.all(np.isfinite(te)) and np.all(np.isfinite(vc))):
            problems.append("nonfinite")
        if problems:
            raise ProtocolError(f"语义缓存内容核验失败 {problems}；停止，不覆盖")
        gate = protocol.load_json(output_paths["single_batch_gate"])
        if not (gate.get("pass") is True and float(gate.get("max_single_batch_cosine_diff", 1.0)) <= 1e-4):
            raise ProtocolError("语义缓存 single_batch_gate 未通过；停止，不覆盖")
        write_status = {"status": "REUSED", "n_images": int(emb.shape[0]),
                        "frozen_protocol_sha256": frozen_sha, "outputs_sha256": saved_sha}
        dump_json(write_status, run_root / "status" / "extract-semantic.json")
        return write_status

    import torch

    model = load_model(weights_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    enc, text_emb, tok_meta, _, processor = encode_texts(weights_dir)
    dim = int(text_emb.shape[1])

    view_coords = {}
    embeddings = np.zeros((len(file_names), 5, dim), dtype=np.float32)
    idx = 0
    bs = batch_size
    used_batch_sizes = []
    n_done = 0
    while idx < len(file_names):
        batch_names = file_names[idx: idx + bs]
        batch_tensors = []
        try:
            for fn in batch_names:
                tensors, meta = load_image_views(images_dir / fn)
                batch_tensors.extend(tensors)
                view_coords[fn] = meta
        except Exception as e:  # noqa: BLE001
            raise ProtocolError(f"视图预处理失败: {batch_names}: {e!r}") from e
        try:
            feats = _forward_images(model, batch_tensors, device)  # [B*5, d]
        except torch.cuda.OutOfMemoryError:
            if bs > 1:
                bs = bs // 2  # 8→4→2→1
                used_batch_sizes.append(bs)
                continue
            raise
        if not np.all(np.isfinite(feats)):
            raise NonFiniteError("图像特征非有限")
        f = _l2(feats)
        embeddings[idx: idx + len(batch_names)] = f.reshape(len(batch_names), 5, dim)
        n_done += len(batch_names)
        idx += len(batch_names)
        if n_done % 200 < bs:
            print(f"[extract-semantic] {n_done}/{len(file_names)}")

    used_batch_sizes.append(bs)
    # 数值合同（protocol.COSINE_NUMERIC_CONTRACT）：FP64 einsum → 唯一量化点 cast FP32；
    # 下游一律消费 view_cosines.npy 的 FP32 值（可再升精度，但不得另起量化点）
    view_cosines = np.einsum("nvd,td->nvt", embeddings.astype(np.float64), text_emb.astype(np.float64))
    view_cosines = view_cosines.astype(np.float32)
    if not np.all(np.isfinite(view_cosines)):
        raise NonFiniteError("view_cosines 非有限")

    np.save(emb_path, embeddings)
    np.save(sem_dir / "text_embeddings.npy", text_emb)
    np.save(sem_dir / "view_cosines.npy", view_cosines)
    np.save(sem_dir / "text_input_ids.npy", enc["input_ids"].numpy().astype(np.int64))

    # 单张/批量一致性门：抽8张图（首/尾/中/最小/最大尺寸等近似均匀）单图前向对比
    probe_idx = np.linspace(0, len(file_names) - 1, 8).astype(int).tolist()
    max_diff = 0.0
    for pi in probe_idx:
        fn = file_names[pi]
        tensors, _ = load_image_views(images_dir / fn)
        single = _forward_images(model, tensors, device)
        single = _l2(single).reshape(5, dim)
        d = float(np.max(np.abs(single - embeddings[pi])))
        max_diff = max(max_diff, d)
    if max_diff > 1e-4:
        dump_json({"max_single_batch_cosine_diff": max_diff}, sem_dir / "single_batch_gate.json")
        raise ProtocolError(f"单张/批量cosine最大差 {max_diff:.3e} > 1e-4")
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()
    gate = {"max_single_batch_cosine_diff": max_diff, "probe_indices": probe_idx, "pass": True}
    dump_json(gate, sem_dir / "single_batch_gate.json")
    dump_json(
        {fn: view_coords[fn] for fn in file_names},
        sem_dir / "view_coords_all.json",
    )
    # 所有输出落盘后计算逐文件SHA并写入meta（meta是缓存复用的权威清单）
    meta = {
        "model_id": protocol.SIGLIP_MODEL_ID,
        "revision": protocol.SIGLIP_REVISION,
        "model_sha256": model_hash,
        "weights_dir": str(weights_dir),
        "dim": dim,
        "file_order": file_names,
        "members_sha256": member_sha,
        "view_coords": {fn: view_coords[fn] for fn in file_names[:3]},
        "view_coord_rule": "cw=ceil(0.6W), ch=ceil(0.6H), PIL右/下边界排除；全量坐标在 view_coords_all.json",
        "batch_sizes": used_batch_sizes,
        "tokenizer": tok_meta,
        "attention": "eager",
        "dtype": "float32",
        "code_sha256": _module_sha256(),
        "pillow_version": _pillow_version(),
        "numpy_version": _numpy_version(),
        "cosine_numeric_contract": protocol.COSINE_NUMERIC_CONTRACT,
        "frozen_protocol_sha256": frozen_sha,
        "outputs_sha256": {k: sha256_file(p) for k, p in output_paths.items()},
    }
    dump_json(meta, meta_path)
    dump_json({"status": "COMPLETE", "n_images": len(file_names), "dim": dim,
               "batch_sizes": used_batch_sizes, "single_batch_gate": gate},
              run_root / "status" / "extract-semantic.json")
    print(f"[extract-semantic] COMPLETE {len(file_names)}图×5视图 dim={dim} 单张/批量最大差={max_diff:.3e}")
    return {"status": "COMPLETE", "dim": dim}


def build_branch_features(run_root: Path) -> dict:
    """从 view_cosines 生成 S8/S16 特征矩阵 [1100, 8] / [1100, 16]。

    数值合同：直接消费 view_cosines.npy 的 FP32 值；此处不再引入新的量化点，
    返回FP32矩阵（下游头拟合可升精度到F64）。
    """
    sem_dir = run_root / "semantic"
    vc = np.load(sem_dir / "view_cosines.npy")  # [1100,5,8]
    if vc.shape[1] != 5 or vc.shape[2] != 8:
        raise ProtocolError(f"view_cosines 形状异常: {vc.shape}")
    s8 = vc[:, 0, :]
    s16 = np.concatenate([vc[:, 0, :], np.max(vc[:, 1:5, :], axis=1)], axis=1)
    if not (np.all(np.isfinite(s8)) and np.all(np.isfinite(s16))):
        raise NonFiniteError("分支特征非有限")
    return {"S8": s8, "S16": s16}
