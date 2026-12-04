"""Bounded microbatch inference that preserves the whole-list reference semantics.

Facts about the installed Ultralytics 8.4.78 that this module is built around:

- ``model.predict(source=[str, ...])`` routes the list through ``check_source`` ->
  ``autocast_list`` -> ``LoadPilAndNumpy``; the whole list becomes ONE batch and
  ``pre_transform`` computes ``same_shapes`` over the ENTIRE list.  A 5313-image list is
  therefore one 5313-image forward (OOM risk), and the letterbox mode is decided once
  for the whole set.
- ``model.predict`` forces ``batch=1`` / ``rect=True`` per-call defaults, but for an
  in-memory list the batch value is irrelevant; the split behaviour we need must be
  implemented explicitly.

The bounded path here:
- decodes microbatches of at most ``microbatch`` images (default 16, alternative 8)
  with the exact reference decoding semantics and verifies each decoded array against
  the prepare-stage pixel fingerprint;
- freezes ``global_same_shapes`` from the FULL decoded member set and passes it into the
  original ``LetterBox`` construction, so a same-size microbatch or a size-1 tail batch
  inside a mixed set keeps the whole-set geometry (it must NOT fall back to the
  per-batch or single-image rect path);
- reuses ``DetectionPredictor.preprocess/inference/postprocess`` unchanged, so the
  forward, NMS (conf 0.001 / iou 0.7 / max_det 300 / agnostic False), box scaling and
  results construction are the original library code.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.data.loaders import SourceTypes
from ultralytics.models.yolo.detect import DetectionPredictor
from ultralytics.utils.checks import check_imgsz

from .common import CONF, DEVICE_DEFAULT, IMGSZ, IOU, MAX_DET, InputError, StateError
from .reference_io import decoded_pixel_sha, reference_load_bgr


class N3ChunkedReferenceSource:
    """Microbatch source with whole-list loading semantics and per-image verification."""

    mode = "image"
    source_type = SourceTypes(stream=False, screenshot=False, from_img=True, tensor=False)

    def __init__(
        self,
        members: list[dict],
        microbatch: int,
        *,
        verify_pixel_sha: bool = True,
        verify_decoded_shape: bool = True,
    ):
        if microbatch < 1:
            raise InputError(f"microbatch must be >= 1, got {microbatch}")
        if not members:
            raise InputError("source requires a non-empty member list")
        self.members = members
        self.files = [str(m["path"]) for m in members]
        self.bs = int(microbatch)
        self.verify_pixel_sha = verify_pixel_sha
        self.verify_decoded_shape = verify_decoded_shape
        self.count = 0
        self._next_index = 0
        self.batch_count = 0
        self.batch_sizes: list[int] = []
        self.batch_same_shapes: list[bool] = []
        self.decode_seconds = 0.0
        self.decode_workers = 0

    def __len__(self) -> int:
        return (len(self.members) + self.bs - 1) // self.bs

    def __iter__(self) -> "N3ChunkedReferenceSource":
        self.count = 0
        self._next_index = 0
        return self

    def _decode_member(self, member: dict) -> np.ndarray:
        array = reference_load_bgr(member["path"])
        height, width = int(array.shape[0]), int(array.shape[1])
        if self.verify_decoded_shape and (width, height) != (int(member["width"]), int(member["height"])):
            raise StateError(
                f"decoded shape {(width, height)} for {member['file_name']} != prepared {(member['width'], member['height'])}"
            )
        if self.verify_pixel_sha:
            actual = decoded_pixel_sha(array)
            if actual != member["decoded_pixel_sha256"]:
                raise StateError(f"decoded pixel fingerprint mismatch for {member['file_name']}")
        return array

    def __next__(self) -> tuple[list[str], list[np.ndarray], list[str]]:
        start = self._next_index
        if start >= len(self.members):
            raise StopIteration
        chunk = self.members[start : start + self.bs]
        self._next_index += self.bs
        started = time.perf_counter()
        images = [self._decode_member(member) for member in chunk]
        self.decode_seconds += time.perf_counter() - started
        self.batch_count += 1
        self.batch_sizes.append(len(images))
        self.batch_same_shapes.append(len({image.shape for image in images}) == 1)
        self.count = self.batch_count  # consumed batches (dataset.count semantics for logs)
        return (
            [str(member["path"]) for member in chunk],
            images,
            [""] * len(images),
        )


class N3BoundedDetectionPredictor(DetectionPredictor):
    """``DetectionPredictor`` whose LetterBox ``same_shapes`` is bound to the full set."""

    def configure_global_same_shapes(self, global_same_shapes: bool) -> None:
        self._n3_global_same_shapes = bool(global_same_shapes)

    def setup_source(self, source=None, stride: int | None = None):
        if isinstance(source, N3ChunkedReferenceSource):
            self.imgsz = check_imgsz(self.args.imgsz, stride=stride or self.model.stride, min_dim=2)
            self.dataset = source
            self.source_type = source.source_type
            self.vid_writer = {}
            return
        return super().setup_source(source, stride=stride)

    def pre_transform(self, im: list[np.ndarray]) -> list[np.ndarray]:
        if not hasattr(self, "_n3_global_same_shapes"):
            raise StateError("global_same_shapes must be configured before pre_transform")
        same_shapes = self._n3_global_same_shapes
        letterbox = LetterBox(
            self.imgsz,
            auto=same_shapes
            and self.args.rect
            and (self.model.format == "pt" or (getattr(self.model, "dynamic", False) and self.model.format != "imx")),
            stride=self.model.stride,
        )
        return [letterbox(image=x) for x in im]


def build_predictor(weight_path: str | Path, *, device: str, microbatch: int, verbose: bool = False,
                    global_same_shapes: bool):
    """Create the bounded predictor for one production weight with reference-equal args."""
    from ultralytics import YOLO

    model = YOLO(str(weight_path))
    overrides = {
        **model.overrides,
        "conf": CONF,
        "iou": IOU,
        "max_det": MAX_DET,
        "half": False,
        "augment": False,
        "agnostic_nms": False,
        "rect": True,
        "imgsz": IMGSZ,
        "batch": int(microbatch),
        "device": device,
        "verbose": verbose,
        "save": False,
        "mode": "predict",
    }
    predictor = N3BoundedDetectionPredictor(overrides=overrides, _callbacks=model.callbacks)
    predictor.configure_global_same_shapes(global_same_shapes)
    predictor.setup_model(model=model.model, verbose=verbose)
    return model, predictor


def extract_result(result) -> dict:
    """Per-image score/boxes exactly as the frozen contract reads them."""
    height, width = int(result.orig_shape[0]), int(result.orig_shape[1])
    boxes: list[list[float]] = []
    if result.boxes is not None and len(result.boxes) > 0:
        xyxy = result.boxes.xyxy.detach().cpu().tolist()
        confidence = result.boxes.conf.detach().cpu().tolist()
        classes = result.boxes.cls.detach().cpu().tolist()
        for coords, score, cls in zip(xyxy, confidence, classes):
            boxes.append([float(value) for value in coords] + [float(score), float(cls)])
    score = max((box[4] for box in boxes), default=0.0)
    return {"score": float(score), "boxes": boxes, "width": width, "height": height}


def apply_precision_profile() -> dict:
    """Fix the current-platform FP32 profile: TF32 off everywhere, no AMP/half."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:  # pragma: no cover - older torch without the setter
        pass
    return {
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_amp_autocast": torch.is_autocast_enabled(),
    }


def run_bounded_batches(
    predictor: N3BoundedDetectionPredictor,
    source: N3ChunkedReferenceSource,
    *,
    on_image=None,
) -> dict:
    """Iterate the bounded pipeline once, streaming results per microbatch.

    ``on_image(index, member, extraction)`` is called for every image in frozen order.
    Returns timing/VRAM/memory stats for the receipt.
    """
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    started = time.perf_counter()
    n = 0
    internal_speed: list[dict] = []
    generator = predictor(source=source, stream=True)
    for result in generator:
        member = source.members[n]
        extraction = extract_result(result)
        extraction["speed"] = dict(getattr(result, "speed", {}) or {})
        if on_image is not None:
            on_image(n, member, extraction)
        n += 1
    total_seconds = time.perf_counter() - started
    stats = {
        "members": n,
        "seconds": total_seconds,
        "decode_seconds": source.decode_seconds,
        "peak_device_memory_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        "peak_device_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else 0,
        "batch_sizes": list(source.batch_sizes),
        "batch_same_shapes_observed": list(source.batch_same_shapes),
    }
    if n != len(source.members):
        raise StateError(f"bounded run produced {n} results for {len(source.members)} members")
    return stats


def run_bounded_scores(
    weight_path: str | Path,
    weight_sha256: str,
    members: list[dict],
    *,
    microbatch: int,
    global_same_shapes: bool,
    device: str = DEVICE_DEFAULT,
    verify_pixel_sha: bool = True,
    on_image=None,
) -> tuple[list[dict], dict]:
    """Convenience driver: one model over all members, streaming per-image extractions."""
    from .common import sha256_file

    actual_sha = sha256_file(weight_path)
    if actual_sha != weight_sha256:
        raise InputError(f"weight sha mismatch for {weight_path}: {actual_sha}")

    load_started = time.perf_counter()
    model, predictor = build_predictor(
        weight_path, device=device, microbatch=microbatch, global_same_shapes=global_same_shapes
    )
    load_seconds = time.perf_counter() - load_started

    source = N3ChunkedReferenceSource(members, microbatch, verify_pixel_sha=verify_pixel_sha)
    rows: list[dict] = []

    def _capture(index: int, member: dict, extraction: dict) -> None:
        rows.append(
            {
                "index": index,
                "file_name": member["file_name"],
                "image_sha256": member["sha256"],
                "score": extraction["score"],
                "boxes": extraction["boxes"],
                "width": extraction["width"],
                "height": extraction["height"],
            }
        )
        if on_image is not None:
            on_image(index, member, extraction)

    stats = run_bounded_batches(predictor, source, on_image=_capture)
    stats["load_seconds"] = load_seconds
    stats["configured_microbatch"] = microbatch
    stats["global_same_shapes"] = bool(global_same_shapes)
    return rows, stats
