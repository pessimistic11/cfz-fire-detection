"""A03b: strict H0 forward consistency receipt.

Three checks in one process:
  1. Official entry point labels (predict_20261118.py directory) vs my labels.
  2. Parent VisualInference.score vs RecordingVisualInference.score must be
     bit-identical floats on every subset image (proves the recording subclass
     does not perturb the forward).
  3. Path/order independence: the same pixels copied under new file names into
     new sub-directories must score bit-identically.
Writes A_一致性回执_20261123.json.
"""
import hashlib
import json
import sys
from pathlib import Path

A_ROOT = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/A_证据恢复")
STAGE = A_ROOT / "out" / "一致性检查"
H0_CODE = Path("F:/AI/决赛准备_20261118/提交材料_20261118/01-代码")
H0_WEIGHTS = Path("F:/AI/决赛准备_20261118/提交材料_20261118/02-权重")
OFFICIAL_THRESHOLD = 0.014730332884937525

sys.path.insert(0, str(H0_CODE))
from visual_inference_20261118 import VisualInference, preprocess, view_boxes  # noqa: E402
import math  # noqa: E402


def sigmoid_of_maximum(maximum):
    return 1 / (1 + math.exp(-maximum)) if maximum >= 0 else math.exp(maximum) / (1 + math.exp(maximum))


class RecordingVisualInference(VisualInference):
    last_max_logit = None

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
                pixels = torch.from_numpy(
                    np.stack([preprocess(image, box) for box in boxes[start:start + 8]])).cuda()
                logits.extend(self.model(pixels).float().cpu().tolist())
        if len(logits) != 21 or not all(math.isfinite(v) for v in logits):
            raise ValueError("视图分数无效")
        maximum = max(logits)
        self.last_max_logit = maximum
        return sigmoid_of_maximum(maximum)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    subset = json.loads((STAGE / "subset_manifest.json").read_text(encoding="utf-8"))
    rows = subset["images"]
    official = json.loads((STAGE / "官方入口结果_20261123.json").read_text(encoding="utf-8"))["predictions"]
    mine = json.loads((STAGE / "自建评分器结果_20261123.json").read_text(encoding="utf-8"))
    mine_by_id = {item["id"]: item for item in mine["per_image"]}

    parent = VisualInference(H0_WEIGHTS)
    recording = RecordingVisualInference(H0_WEIGHTS)

    checks = []
    label_mismatches = []
    score_mismatches = []
    for row in rows:
        image_id = row["id"]
        path = STAGE / "官方入口" / row["official_rel"]
        parent_score = parent.score(path)
        child_score = recording.score(path)
        max_logit = recording.last_max_logit
        mine_row = mine_by_id[image_id]
        official_label = int(official[row["official_rel"]])
        check = {
            "id": image_id,
            "official_label": official_label,
            "my_label": mine_row["prediction_at_t0"],
            "label_equal": official_label == mine_row["prediction_at_t0"],
            "parent_score": parent_score,
            "child_score": child_score,
            "score_bit_equal": parent_score == child_score,
            "score_bit_equal_to_earlier_run": child_score == mine_row["score"],
            "max_logit": max_logit,
            "max_logit_equal_to_earlier_run": max_logit == mine_row["max_logit"],
            "sha256": row["sha256"],
        }
        checks.append(check)
        if not check["label_equal"]:
            label_mismatches.append(image_id)
        if not (check["score_bit_equal"] and check["score_bit_equal_to_earlier_run"]):
            score_mismatches.append(image_id)

    # Path/order independence on the renamed copy.
    renamed_root = STAGE / "改名重排"
    by_sha = {row["sha256"]: row for row in rows}
    independence = []
    for path in sorted(renamed_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        sha = sha256_file(path)
        row = by_sha[sha]
        score = recording.score(path)
        max_logit = recording.last_max_logit
        reference = mine_by_id[row["id"]]
        independence.append({
            "renamed_path": path.relative_to(STAGE).as_posix(),
            "id": row["id"],
            "sha256": sha,
            "score": score,
            "max_logit": max_logit,
            "score_equal_to_original_name": score == reference["score"],
            "max_logit_equal_to_original_name": max_logit == reference["max_logit"],
        })

    independence_failures = [item["id"] for item in independence
                             if not (item["score_equal_to_original_name"]
                                     and item["max_logit_equal_to_original_name"])]

    receipt = {
        "script": "a03b_consistency_receipt_20261123.py",
        "purpose": "prove the shared baseline scorer reproduces the frozen H0 entry point "
                   "exactly and that per-image scores do not depend on path or batch order",
        "threshold": OFFICIAL_THRESHOLD,
        "comparisons": checks,
        "label_mismatches": label_mismatches,
        "score_mismatches": score_mismatches,
        "independence": independence,
        "independence_failures": independence_failures,
        "summary": {
            "compared": len(checks),
            "labels_equal": sum(1 for c in checks if c["label_equal"]),
            "scores_bit_equal_parent_child": sum(1 for c in checks if c["score_bit_equal"]),
            "scores_bit_equal_rerun": sum(1 for c in checks if c["score_bit_equal_to_earlier_run"]),
            "independence_checked": len(independence),
            "independence_equal": sum(1 for i in independence
                                      if i["score_equal_to_original_name"]
                                      and i["max_logit_equal_to_original_name"]),
            "official_fire": sum(1 for c in checks if c["official_label"] == 1),
        },
    }
    out = A_ROOT / "out" / "A_一致性回执_20261123.json"
    out.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt["summary"], ensure_ascii=False))
    print("label_mismatches", label_mismatches)
    print("score_mismatches", score_mismatches)
    ok = (not label_mismatches and not score_mismatches and not independence_failures
          and receipt["summary"]["independence_checked"] == len(checks))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
