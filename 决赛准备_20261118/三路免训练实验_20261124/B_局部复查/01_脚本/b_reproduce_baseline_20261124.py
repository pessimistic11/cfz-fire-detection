"""B: 用 A 的冻结引擎逐图重现"只查光源"撤回决定。

只读冻结输入：21 视图缓存、只查光源检测框、原图、标签另存。不初始化任何模型。
"""
import argparse
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
B_ROOT = HERE.parent
A_DIR = pathlib.Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/A")
D_DIR = pathlib.Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/D")
OPENCV_SHADOW = pathlib.Path(
    "F:/AI/决赛准备_20261118/打榜最高版候选_20261124/验收环境_opencv_20261124")

for path in (str(A_DIR), str(OPENCV_SHADOW)):
    if path not in sys.path:
        sys.path.insert(0, path)

import light_recheck as lr  # noqa: E402

VIEW_CACHE = pathlib.Path(
    "F:/AI/决赛准备_20261118/多尺度视图复核_20261124/A_视图分数/out/A_21视图分数_20261124.jsonl")
LIGHT_ONLY_RESULT = D_DIR / "只查光源实测_20261124_尝试2" / "只查光源结果_20261124.json"
LIGHT_ONLY_JSONL = {
    "historical_D": D_DIR / "只查光源实测_20261124_尝试2" / "historical_D_只查光源检测框_20261124.jsonl",
    "independent_49": D_DIR / "只查光源实测_20261124_尝试2" / "independent_49_只查光源检测框_20261124.jsonl",
}
IMAGE_ROOT = {
    "historical_D": pathlib.Path("F:/AI/离线火情规则研究_1200张_20261123"),
    "independent_49": pathlib.Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/independent_01"),
}
MANIFEST = {
    "historical_D": pathlib.Path(
        "F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/historical_D/manifest_blind.jsonl"),
    "independent_49": pathlib.Path(
        "F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/independent_01/manifest_blind.jsonl"),
}
# 独立集不在 21 视图缓存内；上轮清单前向已存 logits，视图框由尺寸确定性重建。
FALLBACK_LOGITS = {
    "independent_49": pathlib.Path(
        "F:/AI/决赛准备_20261118/光源定位复判实施_20261124/B/04_独立验证49/"
        "B_清单前向检测框_20261124.jsonl"),
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path):
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            rows.setdefault(record["image_id"], []).append(record)
    return rows


def load_manifest(path):
    """C 的无标签清单：身份、路径、尺寸、来源组。"""
    rows = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            rows[record["image_id"]] = {
                "path": record["path"],
                "image_sha256": record["image_sha256"],
                "source_group": record.get("source_group"),
                "width": record.get("width"),
                "height": record.get("height"),
            }
    return rows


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True, choices=sorted(IMAGE_ROOT))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    group = args.group
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    frozen = json.loads(LIGHT_ONLY_RESULT.read_text(encoding="utf-8"))["groups"][group]
    frozen_rows = frozen["rows"]
    detector_rows = load_jsonl(LIGHT_ONLY_JSONL[group])
    identity_rows = load_manifest(MANIFEST[group])
    cache = load_view_cache(VIEW_CACHE)
    fallback = {}
    if group in FALLBACK_LOGITS:
        for image_id, rows in load_jsonl(FALLBACK_LOGITS[group]).items():
            fallback[image_id] = rows[0]

    def view_evidence(image_id, width, height):
        if image_id in cache:
            return cache[image_id]["boxes"], cache[image_id]["logits"]
        entry = fallback[image_id]
        from visual_inference_20261118 import view_boxes
        return [list(box) for box in view_boxes(width, height)], entry["logits"]

    records = []
    mismatches = []
    for image_id in sorted(frozen_rows):
        expected = frozen_rows[image_id]
        identity = identity_rows[image_id]
        path = IMAGE_ROOT[group] / identity["path"]
        digest = sha256_file(path)
        if digest != identity["image_sha256"]:
            raise SystemExit(f"{image_id} SHA 不符")
        if image_id in cache and cache[image_id]["sha256"] != digest:
            raise SystemExit(f"{image_id} 与视图缓存 SHA 不符")
        if image_id not in cache:
            for path_entry in (A_DIR, "F:/AI/决赛准备_20261118/打榜最高版候选_20261124/提交材料_20261118/01-代码"):
                if path_entry not in sys.path:
                    sys.path.insert(0, str(path_entry))
        boxes, logits = view_evidence(image_id, identity["width"], identity["height"])
        decision = lr.recheck(lr.decode_rgb(path.read_bytes()), boxes, logits,
                              detector_rows.get(image_id, ()))
        ok = decision["prediction"] == expected["light_only_prompt"]
        if not ok:
            mismatches.append({"image_id": image_id, "reproduced": decision["prediction"],
                               "frozen": expected["light_only_prompt"],
                               "reasons": decision["reasons"]})
        matched = [c for c, pair in zip(decision["bright"]["components"] if decision["bright"] else [],
                                        decision["matches"])
                   if any(p["matched"] for p in pair["light_pairs"])] if decision["bright"] else []
        records.append({
            "image_id": image_id,
            "image_sha256": digest,
            "path": identity["path"],
            "source_group": identity.get("source_group"),
            "truth": expected["truth"],
            "weight": expected["weight"],
            "small": expected["small"],
            "baseline_visual": decision["baseline_visual"],
            "light_only_frozen": expected["light_only_prompt"],
            "light_only_reproduced": decision["prediction"],
            "harness_reproduced": int(decision["prediction"] == expected["light_only_prompt"]),
            "p": decision["p"],
            "highest_view_index": decision["highest_view_index"],
            "highest_view_box": decision["highest_view_box"],
            "context_crop": decision["context_crop"],
            "reasons": decision["reasons"],
            "matched_component_boxes": [c["box"] for c in matched],
            "matched_component_centroids": [c["centroid"] for c in matched],
            "component_count": len(decision["bright"]["components"]) if decision["bright"] else 0,
            "unmatched_component_labels": decision["unmatched_component_labels"],
            "protected_view_indices": decision["protected_view_indices"],
            "detections": [
                {"view": d["view"], "text_label": d["text_label"], "score": d["score"],
                 "box": d["box"], "kind": d["kind"]}
                for d in decision["detections"] if d["kind"] in ("light", "flame")
            ],
        })

    start_set = [r for r in records if r["baseline_visual"] == 1 and r["light_only_reproduced"] == 0]
    receipt = {
        "script": pathlib.Path(__file__).name,
        "group": group,
        "inputs": {
            "view_cache_sha256": sha256_file(VIEW_CACHE),
            "light_only_result_sha256": sha256_file(LIGHT_ONLY_RESULT),
            "light_only_jsonl_sha256": sha256_file(LIGHT_ONLY_JSONL[group]),
            "manifest_sha256": sha256_file(MANIFEST[group]),
            "light_recheck_sha256": sha256_file(A_DIR / "light_recheck.py"),
            "protocol_sha256": sha256_file(A_DIR / "protocol_20261124.json"),
        },
        "members": len(records),
        "reproduced_mismatches": len(mismatches),
        "mismatch_detail": mismatches[:10],
        "start_set_count": len(start_set),
        "start_set_true_fire": sum(1 for r in start_set if r["truth"] == 1),
        "start_set_false_alarm": sum(1 for r in start_set if r["truth"] == 0),
        "frozen_metrics_light_only": frozen["metrics"]["light_only_prompt"],
    }
    journal = out_dir / f"B_基准重现_{group}_20261124.jsonl"
    with journal.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    receipt["journal"] = str(journal)
    receipt["journal_sha256"] = sha256_file(journal)
    (out_dir / f"B_基准重现回执_{group}_20261124.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
