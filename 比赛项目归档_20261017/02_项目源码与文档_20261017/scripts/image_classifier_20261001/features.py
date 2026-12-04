from __future__ import annotations

import time
from pathlib import Path

from .common import complete_stage, new_stage, protocol_hash, read_json, sha256, verified_stage, write_json


def canvas(path, config):
    from PIL import Image, ImageOps
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        if not width or not height:
            raise ValueError("empty image")
        size = int(config["size"])
        ratio = min(size / width, size / height)
        resized = image.resize((max(1, min(size, round(width*ratio))), max(1, min(size, round(height*ratio)))), Image.Resampling.BICUBIC)
        output = Image.new("RGB", (size, size), tuple(config["pad_rgb"]))
        output.paste(resized, ((size-resized.width)//2, (size-resized.height)//2))
        return output


def pixel_array(path, config):
    import numpy as np
    pixels = np.asarray(canvas(path, config), dtype=np.float32) / np.float32(255)
    pixels = (pixels - np.asarray(config["mean"], dtype=np.float32)) / np.asarray(config["std"], dtype=np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1))


def load_encoder(model_dir, device):
    import torch
    from transformers import AutoModel
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; do not silently fall back to CPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).to(device=device, dtype=torch.float32).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def encode(paths, model, device, config, initial_batch=8, deadline=None):
    import numpy as np
    import torch
    batches = [n for n in [8, 4, 2, 1] if n <= initial_batch]
    if initial_batch not in [8, 4, 2, 1]:
        raise ValueError("batch must be 8,4,2,1")
    features, offset, batch_index = [], 0, 0
    oom_events = []
    started = time.monotonic()
    while offset < len(paths):
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError("feature stage deadline reached; preserve incomplete attempt")
        batch = batches[batch_index]
        selected = paths[offset:offset+batch]
        tensors = None
        try:
            tensors = torch.from_numpy(np.stack([pixel_array(p, config) for p in selected])).to(device)
            with torch.inference_mode():
                vectors = model(pixel_values=tensors).last_hidden_state[:, 0, :].detach().cpu().float().numpy()
            if vectors.shape != (len(selected), 768) or not np.isfinite(vectors).all():
                raise ValueError("nonfinite or incorrectly shaped CLS features")
        except torch.cuda.OutOfMemoryError:
            del tensors
            torch.cuda.empty_cache()
            oom_events.append({"offset": offset, "batch": batch})
            batch_index += 1
            if batch_index == len(batches):
                raise
            continue
        features.append(vectors)
        offset += len(selected)
        del tensors
        if offset % 80 == 0 or offset == len(paths):
            print(f"EXTRACT {offset}/{len(paths)} batch={batch}", flush=True)
    return np.concatenate(features), {"images": len(paths), "seconds": time.monotonic()-started, "final_batch": batches[batch_index], "oom_events": oom_events}


def extract(bundle, output, device="cuda:0", deadline=None):
    import numpy as np
    from .bundle import verify_bundle
    verify_bundle(bundle)
    config = read_json(Path(bundle)/"protocol.json")
    members = read_json(Path(bundle)/"image_manifest.json")
    inputs = {"protocol": protocol_hash(config), "manifest": sha256(Path(bundle)/"image_manifest.json"),
              "model": sha256(Path(bundle)/"model/model.safetensors")}
    if (Path(output)/"complete.json").exists():
        verified_stage(output, inputs)
        return {"reused": True}
    stage = new_stage(output)
    try:
        model = load_encoder(Path(bundle)/"model", device)
        paths = [Path(bundle)/r["bundle_path"] for r in members]
        vectors, report = encode(paths, model, device, config["preprocessing"], deadline=deadline)
        np.save(stage/"features.npy", vectors, allow_pickle=False)
        write_json(stage/"members.json", [{"file_name": r["file_name"], "sha256": r["sha256"]} for r in members])
        write_json(stage/"performance.json", report)
        complete_stage(stage, inputs)
        return report
    except Exception as exc:
        write_json(stage/"failed.json", {"type": type(exc).__name__, "message": str(exc)})
        raise
