"""B: Grounding DINO 光源定位。冻结协议见 A/protocol_20261124.json。

只用公开冻结权重做推理，不训练。每张图两个输入视图（whole / context），
每个视图一次 batch=1 的 FP32 前向。检测框回映到 EXIF 校正后的原图坐标。
"""
import argparse
import hashlib
import io
import json
import math
import os
import pathlib
import sys
import time

# ---------------------------------------------------------------- 冻结常量

PROTOCOL_ID = "CFZ_light_source_recheck_20261124"
MODEL_ID = "IDEA-Research/grounding-dino-tiny"
MODEL_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
WEIGHT_FILE = "model.safetensors"
WEIGHT_BYTES = 689359096
WEIGHT_SHA256 = "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"

PROMPT = "lamp. light bulb. vehicle headlight. window. doorway. flame."
LIGHT_LABELS = ("lamp", "light bulb", "vehicle headlight", "headlight", "window", "doorway")
FLAME_LABEL = "flame"
LIGHT_MIN_SCORE = 0.40
LIGHT_MAX_AREA_RATIO = 0.30
CONTEXT_RATIO = (3, 2)  # 宽高各 1.5 倍
SHORT_EDGE = 640
LONG_EDGE_MAX = 1024
POST_THRESHOLD = 0.25
POST_TEXT_THRESHOLD = 0.25

PROCESSOR_FILES = (
    "config.json",
    "preprocessor_config.json",
    "added_tokens.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)

VIEW_WHOLE = "whole"
VIEW_CONTEXT = "context"

# cv2 在决赛环境里是解包 wheel 的影子安装，需显式加入搜索路径。
OPENCV_SHADOW = pathlib.Path(
    "F:/AI/决赛准备_20261118/打榜最高版候选_20261124/验收环境_opencv_20261124")


def ensure_opencv(path=None):
    import sys
    target = pathlib.Path(path) if path else OPENCV_SHADOW
    if str(target) not in sys.path:
        sys.path.insert(0, str(target))
    import cv2
    return cv2


# ---------------------------------------------------------------- 工具函数

def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def normalize_label(label):
    """小写、去首尾空白与句点。"""
    return (label or "").strip().strip(".").strip().lower()


def context_crop_of(box, width, height, ratio=CONTEXT_RATIO):
    """最高分视图以中心为基准宽高各扩大 1.5 倍。

    上左向下取整、下右向上取整，再裁进原图；半开区间。
    """
    left, top, right, bottom = box
    center_x = (left + right) / 2
    center_y = (top + bottom) / 2
    half_w = (right - left) * ratio[0] / (2 * ratio[1])
    half_h = (bottom - top) * ratio[0] / (2 * ratio[1])
    crop_left = math.floor(center_x - half_w)
    crop_top = math.floor(center_y - half_h)
    crop_right = math.ceil(center_x + half_w)
    crop_bottom = math.ceil(center_y + half_h)
    crop_left = max(0, min(crop_left, width))
    crop_top = max(0, min(crop_top, height))
    crop_right = max(0, min(crop_right, width))
    crop_bottom = max(0, min(crop_bottom, height))
    return [int(crop_left), int(crop_top), int(crop_right), int(crop_bottom)]


def clip_box(box, width, height):
    left, top, right, bottom = box
    left = min(max(float(left), 0.0), float(width))
    top = min(max(float(top), 0.0), float(height))
    right = min(max(float(right), 0.0), float(width))
    bottom = min(max(float(bottom), 0.0), float(height))
    return [left, top, right, bottom]


def box_is_empty(box):
    return not (box[2] > box[0] and box[3] > box[1])


def classify_label(norm_label):
    if norm_label in LIGHT_LABELS:
        return "light"
    if norm_label == FLAME_LABEL:
        return "flame"
    return "other"


# ---------------------------------------------------------------- 模型绑定

def binding(model_dir):
    """逐文件 SHA-256 与来源登记。"""
    model_dir = pathlib.Path(model_dir)
    files = {}
    for name in PROCESSOR_FILES + (WEIGHT_FILE, "README.md"):
        path = model_dir / name
        files[name] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    record = {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "license": "Apache-2.0",
        "source": "https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/" + MODEL_REVISION,
        "download_endpoint": "https://hf-mirror.com (官方仓库镜像，内容以 SHA-256 校验)",
        "local_files_only": True,
        "trust_remote_code": False,
        "use_safetensors": True,
        "files": files,
        "weight_check": {
            "file": WEIGHT_FILE,
            "expected_bytes": WEIGHT_BYTES,
            "expected_sha256": WEIGHT_SHA256,
            "actual_bytes": files[WEIGHT_FILE]["bytes"],
            "actual_sha256": files[WEIGHT_FILE]["sha256"],
            "match": (files[WEIGHT_FILE]["bytes"] == WEIGHT_BYTES
                      and files[WEIGHT_FILE]["sha256"] == WEIGHT_SHA256),
        },
        "runtime_overrides": {
            "processor_size": {
                "reason": "仓库 preprocessor_config.json 为 800/1333，协议锁定 640/1024",
                "value": {"shortest_edge": SHORT_EDGE, "longest_edge": LONG_EDGE_MAX},
            },
            "disable_custom_kernels": True,
            "precision": "float32",
            "batch": 1,
            "tf32_matmul": False,
            "tf32_cudnn": False,
            "tf32_scope": "detector_only",
        },
        "prompt": PROMPT,
    }
    if not record["weight_check"]["match"]:
        raise RuntimeError("权重字节数或 SHA-256 与协议不一致")
    return record


# ---------------------------------------------------------------- 检测器

class Detector:
    def __init__(self, model_dir, device="cuda"):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch
        from transformers import AutoProcessor, GroundingDinoConfig, GroundingDinoForObjectDetection

        self.torch = torch
        self.device = device
        model_dir = pathlib.Path(model_dir)

        config = GroundingDinoConfig.from_pretrained(str(model_dir), local_files_only=True)
        config.disable_custom_kernels = True
        model = GroundingDinoForObjectDetection.from_pretrained(
            str(model_dir),
            config=config,
            use_safetensors=True,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.float32,
        )
        self.model = model.eval().requires_grad_(False).to(device)
        self.processor = AutoProcessor.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False
        )
        self.processor.image_processor.size = {
            "shortest_edge": SHORT_EDGE,
            "longest_edge": LONG_EDGE_MAX,
        }
        self.prompt = PROMPT

    def _tf32_off(self):
        torch = self.torch
        state = (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        return state

    def _tf32_restore(self, state):
        self.torch.backends.cuda.matmul.allow_tf32 = state[0]
        self.torch.backends.cudnn.allow_tf32 = state[1]

    def detect(self, image):
        """返回该输入视图的后处理框，坐标为输入图像像素坐标（半开 XYXY）。"""
        torch = self.torch
        width, height = image.size
        inputs = self.processor(images=image, text=self.prompt, return_tensors="pt")
        inputs = {key: (value.to(self.device) if hasattr(value, "to") else value)
                  for key, value in inputs.items()}
        state = self._tf32_off()
        try:
            with torch.inference_mode():
                outputs = self.model(**inputs)
        finally:
            self._tf32_restore(state)
        if not torch.isfinite(outputs.pred_boxes).all():
            raise RuntimeError("检测框输出含非有限值")
        # 有效文本词元之外的 logits 由模型以 -inf 掩码（modeling_grounding_dino.py:1361），
        # 不参与后处理，只校验实际使用的前 valid 列。
        valid_tokens = outputs.input_ids.shape[1]
        if not torch.isfinite(outputs.logits[..., :valid_tokens]).all():
            raise RuntimeError("检测 logit 输出含非有限值")
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            input_ids=inputs["input_ids"],
            threshold=POST_THRESHOLD,
            text_threshold=POST_TEXT_THRESHOLD,
            target_sizes=[(height, width)],
        )
        result = results[0]
        detections = []
        for score, box, text_label in zip(result["scores"], result["boxes"], result["text_labels"]):
            detections.append({
                "text_label": text_label,
                "score": float(score),
                "box": [float(value) for value in box],
            })
        return detections

    def peak_reserved_mib(self):
        return self.torch.cuda.max_memory_reserved() / 2 ** 20

    def reset_peak(self):
        self.torch.cuda.reset_peak_memory_stats()


def load_rgb(path):
    from PIL import Image, ImageOps
    with Image.open(path, formats=["JPEG", "PNG"]) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def postprocess_view(detections, crop, width, height):
    """把输入视图坐标回映到原图，裁进原图，过滤空框与超面积光源框。

    返回 (detections_out, diagnostics)。detections_out 保留全部后处理框。
    """
    offset_x, offset_y = crop[0], crop[1]
    image_area = float(width * height)
    out = []
    diagnostics = {
        "dropped_empty": 0,
        "dropped_light_area": 0,
        "light_boxes": 0,
        "flame_boxes": 0,
        "other_boxes": 0,
    }
    for detection in detections:
        label_raw = detection["text_label"]
        label_norm = normalize_label(label_raw)
        role = classify_label(label_norm)
        box = [
            detection["box"][0] + offset_x,
            detection["box"][1] + offset_y,
            detection["box"][2] + offset_x,
            detection["box"][3] + offset_y,
        ]
        box = clip_box(box, width, height)
        if box_is_empty(box):
            diagnostics["dropped_empty"] += 1
            continue
        if role == "light":
            area = (box[2] - box[0]) * (box[3] - box[1])
            if area > LIGHT_MAX_AREA_RATIO * image_area:
                diagnostics["dropped_light_area"] += 1
                continue
        out.append({
            "text_label": label_raw,
            "text_label_norm": label_norm,
            "role": role,
            "score": detection["score"],
            "box": box,
        })
        diagnostics[role + "_boxes"] += 1
    return out, diagnostics


def run_image(detector, image, view_boxes):
    """对一张图按 whole / context 两个视图推理。

    view_boxes: [(view_name, crop), ...]，crop 为原图半开坐标。
    返回 rows 列表。
    """
    rows = []
    for view_name, crop in view_boxes:
        width, height = image.size
        left, top, right, bottom = crop
        sub = image.crop((left, top, right, bottom))
        started = time.perf_counter()
        try:
            raw = detector.detect(sub)
        except Exception as error:  # 显式登记，不吞
            rows.append({
                "view": view_name,
                "crop": [int(value) for value in crop],
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
                "detections": [],
                "seconds": round(time.perf_counter() - started, 4),
            })
            continue
        elapsed = time.perf_counter() - started
        detections, diagnostics = postprocess_view(raw, crop, width, height)
        rows.append({
            "view": view_name,
            "crop": [int(value) for value in crop],
            "status": "ok",
            "input_width": right - left,
            "input_height": bottom - top,
            "raw_count": len(raw),
            "detections": detections,
            "diagnostics": diagnostics,
            "seconds": round(elapsed, 4),
        })
    return rows


def plan_views(view_boxes, width, height, highest_index):
    """whole 加最高分视图的上下文裁剪；两者相同只跑一次。"""
    full = [0, 0, width, height]
    highest = list(view_boxes[highest_index])
    plans = [(VIEW_WHOLE, full)]
    context = context_crop_of(highest, width, height)
    if context != full:
        plans.append((VIEW_CONTEXT, context))
    return plans, highest, context


# ---------------------------------------------------------------- 命令行

def load_view_cache(path):
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            rows[record["id"]] = record
    return rows


def highest_view_index(logits):
    """稳定 sigmoid 的 argmax；同分取原始顺序最早视图。"""
    maximum = max(logits)
    return logits.index(maximum)


def cmd_verify(args):
    """登记文件哈希；离线加载并报显存与设备。"""
    record = binding(args.model_dir)
    import torch
    record["environment"] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device_total_mib": (torch.cuda.get_device_properties(0).total_memory / 2 ** 20)
        if torch.cuda.is_available() else None,
    }
    started = time.perf_counter()
    detector = Detector(args.model_dir)
    record["load_seconds"] = round(time.perf_counter() - started, 3)
    record["load_peak_reserved_mib"] = round(detector.peak_reserved_mib(), 1)
    record["processor_resolved_size"] = detector.processor.image_processor.size
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.out:
        pathlib.Path(args.out).write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description="B 光源检测")
    sub = parser.add_subparsers(dest="command", required=True)

    verify = sub.add_parser("verify", help="文件哈希与离线加载")
    verify.add_argument("--model-dir", required=True)
    verify.add_argument("--out")
    verify.set_defaults(func=cmd_verify)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
