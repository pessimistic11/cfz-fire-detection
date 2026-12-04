"""Exercise rule edges and real H0 view batches using four official training images."""
from dataclasses import replace
from importlib.util import module_from_spec, spec_from_file_location
import math
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image, ImageOps, UnidentifiedImageError

import D_多尺度独立复算_20261124 as audit


def module(name, path):
    spec = spec_from_file_location(name, path)
    result = module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def expect_failure(error, callback):
    try:
        callback()
    except error:
        return
    raise ValueError(f"Missing {error.__name__}")


def boundary_tests(rule):
    cases = [
        ((2, 0, 12, 11), (0, 0, 10, 10), True),
        ((3, 0, 13, 11), (0, 0, 10, 10), False),
        ((20, 20, 45, 45), (0, 0, 10, 10), False),
        ((0, 0, 10, 10), (0, 0, 10, 10), False),
    ]
    for m, s, expected in cases:
        audit.require(audit.qualifies(m, s) == rule.matches(m, s) == expected, "overlap boundary")
    boxes = audit.view_order(100, 100)
    logits = [-8.] * 21
    logits[5] = logits[6] = 0.
    logits[1] = -1.
    view, _ = audit.view_evidence(boxes, logits)
    original = rule.summarize_views(boxes, logits)
    audit.require(view["winner"] == original.winner == 5, "tie")
    base = audit.T0
    cases = [
        (view, .50, 1, "high_score", 1),
        ({**view, "score": base}, base, 1, "high_score", 1),
        ({**view, "score": math.nextafter(base, 0)}, base, 1, "below_h0", 0),
        (view, .99, 1, "adjacent_support", 1),
        ({**view, "support_logit": math.nextafter(-1., -math.inf)}, .99, 1, "gap_too_large", 0),
        ({**view, "support_logit": -2.}, .99, 2, "adjacent_support", 1),
        ({**view, "winner": 0}, .99, 1, "full_image", 1),
        ({**view, "support_logit": None}, .99, 1, "no_adjacent_match", 1),
    ]
    boundary = math.log(base / (1 - base))
    while rule.sigmoid(boundary) < base:
        boundary = math.nextafter(boundary, math.inf)
    below = math.nextafter(boundary, -math.inf)
    audit.require(rule.sigmoid(below) < base <= rule.sigmoid(boundary), "neighbor threshold edge")
    cases.extend([({**view, "support_logit": candidate}, .99, 8, reason, label)
                  for candidate, reason, label in ((boundary, "adjacent_support", 1),
                                                   (below, "support_below_h0", 0))])
    for evidence, upper, gap, reason, prediction in cases:
        original_case = replace(original, score=evidence["score"], winner=evidence["winner"],
                                support_logit=evidence["support_logit"])
        audit.require(audit.threshold_decision(evidence, upper, gap) ==
                      rule.decide(original_case, upper, gap) == (prediction, reason), reason)
    for invalid in (math.nan, math.inf, -math.inf):
        bad_logits = [invalid, *logits[1:]]
        expect_failure(ValueError, lambda: audit.view_evidence(boxes, bad_logits))
        expect_failure(ValueError, lambda: rule.summarize_views(boxes, bad_logits))
    return ["80% overlap and adjacency", "H0/U and neighbor threshold edges", "gap 1 and 2",
            "first-index tie", "global/high/unpaired pass-through", "non-finite logits"]


def main():
    start = perf_counter()
    rule = module("b_candidate", audit.B / "multiscale_rule.py")
    h0 = module("h0", audit.SEALED / "01-代码/visual_inference_20261118.py")
    synthetic = boundary_tests(rule)
    training = (audit.HERE.parents[2] / "比赛项目归档_20261017/01_最终模型与复现_20261017"
                / "data/official1100")
    records = audit.load(training / "image_sha256_20261017.json")["records"]
    samples = [records[i] for i in (0, 100, 550, 900)]
    images = [training / "images" / r["file_name"] for r in samples]
    for image, sample in zip(images, samples, strict=True):
        audit.require(audit.sha(image) == sample["sha256"], image)

    model = h0.VisualInference(audit.SEALED / "02-权重")
    captured = []

    def capture(_, inputs, output):
        captured.append((len(inputs[0]), output.detach().float().cpu().tolist()))

    hook = model.model.register_forward_hook(capture)

    def scored(path):
        captured.clear()
        score = model.score(path)
        sizes = [n for n, _ in captured]
        audit.require(sizes == [8, 8, 5], "real model batch sizes")
        logits = [p for _, vector in captured for p in vector]
        with Image.open(path, formats=["JPEG", "PNG"]) as image:
            boxes = h0.view_boxes(*ImageOps.exif_transpose(image).size)
        view, _ = audit.view_evidence(boxes, logits)
        audit.require(view["score"] == score, "raw logits agree with real H0")
        reference = rule.summarize_views(boxes, logits)
        labels = []
        for upper in audit.THRESHOLDS:
            for gap in audit.GAPS:
                expected, reason = audit.threshold_decision(view, upper, gap)
                predicted = rule.decide(reference, upper, gap)
                audit.require((expected, reason) == predicted and type(predicted[0]) is int
                              and 0 <= predicted[0] <= int(score >= audit.T0), "rule equivalence")
                labels.append(predicted[0])
        return {"score": score, "h0": int(score >= audit.T0), "batches": sizes,
                "boxes": boxes, "logits": logits, "grid_labels": labels, "winner": view["winner"]}

    try:
        solo = scored(images[0])
        batch = [scored(p) for p in images]
        audit.require(solo == batch[0], "same image alone and with others")
        with TemporaryDirectory(prefix="D_抽检_", dir=audit.HERE) as temp:
            new_locations = []
            for i, image in enumerate(images):
                target = Path(temp) / "renamed" / (f"frame_{len(images) - i}" + image.suffix)
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(image, target)
                new_locations.append(target)
            reversed_batch = [scored(p) for p in reversed(new_locations)]
            audit.require(batch == list(reversed(reversed_batch)), "reverse order/renamed/moved")
            bad = Path(temp) / "bad.jpg"
            bad.write_bytes(b"invalid image")
            expect_failure(UnidentifiedImageError, lambda: model.score(bad))
            expect_failure(FileNotFoundError, lambda: model.score(Path(temp) / "missing.jpg"))
    finally:
        hook.remove()
    receipt = {"boundary_cases": synthetic, "inputs": "official 1,100 training corpus, four samples",
               "candidate_parameters_for_engineering_only": {"upper_grid": audit.THRESHOLDS, "gap_grid": audit.GAPS},
               "one_vs_sequence": True, "rename_relocate_reverse": True, "corrupt_and_missing_raise": True,
               "samples": [{**r, "gpu_probe": run} for r, run in zip(samples, batch, strict=True)],
               "gpu": model.torch.cuda.get_device_name(0), "seconds": round(perf_counter() - start, 3)}
    audit.write_json(audit.HERE / "D_多尺度工程抽检_20261124.json", receipt)
    print({"images": len(batch), "batches": [8, 8, 5], "seconds": receipt["seconds"], "pass": True})


if __name__ == "__main__":
    main()
