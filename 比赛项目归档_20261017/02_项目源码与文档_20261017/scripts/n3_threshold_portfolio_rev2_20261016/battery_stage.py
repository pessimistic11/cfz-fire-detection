"""P0 CPU battery: pixel-exact reference-vs-bounded preprocessing + unit/negative battery.

The preprocessing battery drives the REAL library ``preprocess`` (inherited unchanged)
through two actors:
- reference actor: a plain ``DetectionPredictor`` whose unmodified ``pre_transform``
  computes ``same_shapes`` over the whole list (the original whole-list semantics);
- bounded actor: ``N3BoundedDetectionPredictor`` with ``global_same_shapes`` frozen from
  the whole set, called once per microbatch.

Every case must be pixel-exact (``torch.equal``).  A naive per-batch implementation is
computed for the discriminating cases and must DIFFER, proving the battery is not
vacuous.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from .common import MICROBATCH_ALTERNATIVE, MICROBATCH_DEFAULT, SCOPE, ensure_dir, object_sha, utc_now, write_json
from .bounded_predictor import N3BoundedDetectionPredictor, apply_precision_profile
from .reference_io import compare_with_library_loaders, decoded_pixel_sha, reference_load_bgr


class _DummyModel:
    """Minimal stand-in providing exactly the attributes the predict pipeline reads."""

    format = "pt"
    stride = 32
    fp16 = False
    channels = 3
    names = {0: "fire"}
    dynamic = False
    shapes = None


def _synth(path: Path, width: int, height: int, *, mode: str = "RGB", seed: int = 0, exif_orientation: int | None = None):
    import random

    from PIL import Image, ImageDraw

    r = random.Random(seed)
    if mode == "L":
        base = Image.new("L", (width, height), 40)
    else:
        base = Image.new("RGB", (width, height), (30, 40, 50))
    draw = ImageDraw.Draw(base)
    for _ in range(30):
        x0 = r.randrange(0, max(1, width - 8))
        y0 = r.randrange(0, max(1, height - 8))
        x1 = min(width, x0 + r.randrange(8, max(9, width // 3)))
        y1 = min(height, y0 + r.randrange(8, max(9, height // 3)))
        if mode == "L":
            color = r.randrange(0, 255)
        else:
            color = (r.randrange(120, 255), r.randrange(40, 120), r.randrange(0, 80))
        draw.rectangle([x0, y0, x1, y1], fill=color)
    if exif_orientation is not None:
        exif = base.getexif()
        exif[274] = exif_orientation
        base.save(path, exif=exif)
    else:
        base.save(path)
    return path


def _make_predictor(bounded: bool, global_same_shapes: bool | None):
    from ultralytics.engine.predictor import BasePredictor
    from ultralytics.models.yolo.detect import DetectionPredictor

    cls = N3BoundedDetectionPredictor if bounded else DetectionPredictor
    predictor = cls(overrides={"task": "detect", "mode": "predict", "imgsz": 640, "rect": True, "conf": 0.001, "iou": 0.7, "max_det": 300, "half": False, "augment": False, "agnostic_nms": False, "batch": 16})
    predictor.model = _DummyModel()
    predictor.device = torch.device("cpu")
    predictor.imgsz = (640, 640)
    if bounded:
        predictor.configure_global_same_shapes(bool(global_same_shapes))
    return predictor


def _stack_hashes(predictor, arrays: list[np.ndarray]) -> tuple[torch.Tensor, str]:
    tensor = predictor.preprocess(arrays)
    payload = tensor.numpy().tobytes()
    return tensor, object_sha({"shape": list(tensor.shape), "sha_payload": hashlib.sha256(payload).hexdigest()})


def _case_arrays(paths: list[Path]) -> list[np.ndarray]:
    return [reference_load_bgr(path) for path in paths]


def _run_case(case_id: str, paths: list[Path], microbatch: int, artifacts_dir: Path) -> dict:
    arrays = _case_arrays(paths)
    whole_flag = len({array.shape for array in arrays}) == 1

    reference = _make_predictor(bounded=False, global_same_shapes=None)
    ref_tensor, ref_sha = _stack_hashes(reference, arrays)

    bounded = _make_predictor(bounded=True, global_same_shapes=whole_flag)
    bounded_tensors = []
    batch_shapes = []
    batch_naive_flags = []
    for start in range(0, len(arrays), microbatch):
        chunk = arrays[start : start + microbatch]
        batch_naive_flags.append(len({array.shape for array in chunk}) == 1)
        batch_tensor, _ = _stack_hashes(bounded, chunk)
        bounded_tensors.append(batch_tensor)
        batch_shapes.append(list(batch_tensor.shape))
    bounded_tensor = torch.cat(bounded_tensors, dim=0)

    pixels_exact = torch.equal(ref_tensor, bounded_tensor)
    discriminating_possible = any(flag != whole_flag for flag in batch_naive_flags)

    naive_differs = None
    if discriminating_possible:
        naive_differs_for_case = False
        offset = 0
        for start in range(0, len(arrays), microbatch):
            chunk = arrays[start : start + microbatch]
            naive = _make_predictor(bounded=True, global_same_shapes=len({a.shape for a in chunk}) == 1)
            tensor, _ = _stack_hashes(naive, chunk)
            reference_slice = ref_tensor[offset : offset + len(chunk)]
            if tensor.shape != reference_slice.shape or not torch.equal(tensor, reference_slice):
                naive_differs_for_case = True
            offset += len(chunk)
        naive_differs = naive_differs_for_case

    return {
        "case": case_id,
        "members": len(paths),
        "member_files": [path.name for path in paths],
        "decoded_shapes": [list(array.shape) for array in arrays],
        "global_same_shapes": whole_flag,
        "microbatch": microbatch,
        "reference_tensor_shape": list(ref_tensor.shape),
        "reference_tensor_sha256": ref_sha,
        "bounded_batch_tensor_shapes": batch_shapes,
        "bounded_batch_same_shapes_observed": batch_naive_flags,
        "pixels_exact": bool(pixels_exact),
        "discriminating_possible": bool(discriminating_possible),
        "naive_per_batch_would_differ": naive_differs,
    }


def run_preprocess_battery(run_root: Path) -> dict:
    run_root = Path(run_root)
    engineering = ensure_dir(run_root / "engineering")
    artifacts_dir = ensure_dir(engineering / "battery_images_20261016")
    apply_precision_profile()

    images: dict[str, Path] = {}

    def add(key: str, width: int, height: int, **kwargs) -> None:
        path = artifacts_dir / f"{key}.jpg" if kwargs.get("mode") != "L" else artifacts_dir / f"{key}.png"
        seed = kwargs.pop("seed", len(images) + 11)
        if not path.exists():
            _synth(path, width, height, seed=seed, **kwargs)
        images[key] = path

    # case A: mixed sizes, mixed microbatches, tail of 2 (like fold1 82)
    mixed = []
    for i, (w, h) in enumerate([(640, 480), (852, 480), (480, 640), (500, 300), (600, 400), (640, 480), (300, 500)]):
        key = f"mixed_{i:02d}_{w}x{h}"
        add(key, w, h)
        mixed.append(key)

    # case B: uniform-size set (like fold0 8): auto=True whole-set
    uniform = []
    for i in range(8):
        key = f"uniform_{i:02d}"
        add(key, 960, 544, seed=100 + i)
        uniform.append(key)

    # case C: same-size sub-batch embedded in a mixed set (16 same + others + tail 1)
    embedded = []
    for i in range(16):
        key = f"emb_same_{i:02d}"
        add(key, 1280, 720, seed=200 + i)
        embedded.append(key)
    add("emb_other_0", 1920, 1080, seed=300)
    embedded.append("emb_other_0")

    # case D: 17-image uniform set (16 + tail 1 under whole-set auto=True)
    uniform17 = []
    for i in range(17):
        key = f"u17_{i:02d}"
        add(key, 852, 480, seed=400 + i)
        uniform17.append(key)

    # case E: grayscale + EXIF rotation + portrait/landscape mixed
    special = []
    add("special_gray", 500, 300, mode="L")
    special.append("special_gray")
    path = artifacts_dir / "special_exif6.jpg"
    if not path.exists():
        _synth(path, 600, 400, seed=501, exif_orientation=6)
    images["special_exif6"] = path
    special.append("special_exif6")
    add("special_land", 640, 480, seed=502)
    special.append("special_land")
    add("special_port", 480, 640, seed=503)
    special.append("special_port")

    cases = [
        ("mixed", [images[k] for k in mixed], 2),
        ("uniform8", [images[k] for k in uniform], MICROBATCH_DEFAULT),
        ("uniform8_mb3", [images[k] for k in uniform], 3),
        ("same_size_subbatch_in_mixed", [images[k] for k in embedded], MICROBATCH_DEFAULT),
        ("uniform17_tail1", [images[k] for k in uniform17], MICROBATCH_DEFAULT),
        ("special_modes", [images[k] for k in special], 3),
    ]
    results = [_run_case(case_id, paths, microbatch, artifacts_dir) for case_id, paths, microbatch in cases]

    loader_check = compare_with_library_loaders([images[k] for k in (mixed + special)])
    exif_arrays = reference_load_bgr(images["special_exif6"])

    discrimination_cases = [r for r in results if r["discriminating_possible"]]
    all_exact = all(r["pixels_exact"] for r in results)
    discrimination_ok = len(discrimination_cases) >= 3 and all(
        r["naive_per_batch_would_differ"] for r in discrimination_cases
    )

    battery = {
        "schema_version": 1,
        "scope": f"{SCOPE}_preprocess_battery",
        "created_at_utc": utc_now(),
        "actor": "real BasePredictor.preprocess + DetectionPredictor/N3BoundedDetectionPredictor pre_transform (dummy model, CPU)",
        "cases": results,
        "all_pixels_exact": bool(all_exact),
        "naive_per_batch_discrimination_ok": bool(discrimination_ok),
        "reference_loader_vs_library": loader_check,
        "exif_case_decoded_shape": list(exif_arrays.shape),
        "pass": bool(all_exact and discrimination_ok and loader_check["pass"]),
    }
    battery["battery_sha256"] = object_sha(battery)
    write_json(engineering / "preprocess_battery_20261016.json", battery)
    return battery


def run_unit_battery(run_root: Path, python_exe: Path) -> dict:
    """Run the pytest unit/negative battery and record the receipt."""
    import subprocess
    import tempfile

    run_root = Path(run_root)
    engineering = ensure_dir(run_root / "engineering")
    report_path = engineering / "pytest_report_20261016.json"
    junit_path = engineering / "pytest_junit_20261016.xml"
    junit_tmp = Path(tempfile.gettempdir()) / "n3_threshold_pytest_junit.xml"
    if junit_tmp.exists():
        junit_tmp.unlink()
    completed = subprocess.run(
        [
            str(python_exe), "-m", "pytest",
            "scripts/n3_threshold_portfolio_rev2_20261016/tests/test_units.py",
            "-q", "--no-header", "-p", "no:cacheprovider",
            f"--junitxml={junit_tmp}",
        ],
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True, text=True, timeout=1200,
    )
    junit_text = junit_tmp.read_text(encoding="utf-8") if junit_tmp.is_file() else ""
    if junit_text and not junit_path.exists():
        junit_path.write_text(junit_text, encoding="utf-8")
    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_pytest_battery",
        "created_at_utc": utc_now(),
        "command": completed.args,
        "exit_code": completed.returncode,
        "stdout_tail": completed.stdout.splitlines()[-25:],
        "stderr_tail": completed.stderr.splitlines()[-10:],
        "junit": str(junit_path) if junit_path.exists() else None,
        "junit_sha256": __import__("hashlib").sha256(junit_text.encode("utf-8")).hexdigest() if junit_text else None,
        "pass": completed.returncode == 0,
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    write_json(engineering / "pytest_receipt_20261016.json", receipt)
    return receipt
