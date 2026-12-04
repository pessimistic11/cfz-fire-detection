"""Inference-only port of the frozen V_official visual forward pass."""
import json
import math
import os


def view_boxes(width, height):
    boxes = [(0, 0, width, height)]
    for ratio, count in ((0.6, 2), (0.3, 4)):
        crop_width = min(width, math.ceil(width * ratio))
        crop_height = min(height, math.ceil(height * ratio))
        for row in range(count):
            for column in range(count):
                x = math.floor(column * (width - crop_width) / (count - 1) + 0.5)
                y = math.floor(row * (height - crop_height) / (count - 1) + 0.5)
                boxes.append((x, y, x + crop_width, y + crop_height))
    return boxes


def preprocess(image, box):
    import numpy as np
    from PIL import Image

    crop = image.crop(box)
    width, height = crop.size
    scale = 384 / max(width, height)
    new_width = max(1, min(384, math.floor(width * scale + 0.5)))
    new_height = max(1, min(384, math.floor(height * scale + 0.5)))
    crop = crop.resize((new_width, new_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (384, 384), (128, 128, 128))
    canvas.paste(crop, ((384 - new_width) // 2, (384 - new_height) // 2))
    return (np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255 - 0.5) / 0.5


class VisualInference:
    def __init__(self, weights):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        import torch
        from transformers import SiglipVisionModel

        config = json.loads((weights / "pack_config.json").read_text(encoding="utf-8"))
        if config["candidate"] != "V_official" or config["FINAL_YN_seeds"] != []:
            raise ValueError("权重目录的模型身份不匹配")
        self.threshold = float(config["threshold"])
        if self.threshold != 0.014730332884937525:
            raise ValueError("权重目录的固定阈值不匹配")
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("需要支持 BF16 的 NVIDIA CUDA 设备")
        # Pin the historical Windows inference backend settings.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True

        class VisualHead(torch.nn.Module):
            def __init__(self, vision):
                super().__init__()
                self.vision = vision
                self.head = torch.nn.Linear(vision.config.hidden_size, 1)

            def forward(self, pixels):
                features = self.vision(pixel_values=pixels).pooler_output
                return self.head(torch.nn.functional.normalize(features.float(), dim=-1)).squeeze(-1)

        vision = SiglipVisionModel.from_pretrained(str(weights / "vision_weights"), local_files_only=True,
                                                 attn_implementation="eager", dtype=torch.float32)
        model = VisualHead(vision)
        state = torch.load(weights / "models/FINAL_VISUAL/last.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(state, strict=True)
        self.model = model.eval().requires_grad_(False).cuda()
        self.torch = torch

    def score(self, path):
        import numpy as np
        from PIL import Image, ImageOps

        with Image.open(path, formats=["JPEG", "PNG"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        boxes = view_boxes(*image.size)
        logits = []
        torch = self.torch
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(boxes), 8):
                pixels = torch.from_numpy(np.stack([preprocess(image, box) for box in boxes[start:start + 8]])).cuda()
                logits.extend(self.model(pixels).float().cpu().tolist())
        if len(logits) != 21 or not all(math.isfinite(value) for value in logits):
            raise ValueError("视图分数无效")
        maximum = max(logits)
        return 1 / (1 + math.exp(-maximum)) if maximum >= 0 else math.exp(maximum) / (1 + math.exp(maximum))

    def peak_reserved_mib(self):
        return self.torch.cuda.max_memory_reserved() / 2**20
