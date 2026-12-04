"""A45: error-evidence table for the anchors.

Rows: the four historical false positives A1 suppresses, the extra false positive
A2 suppresses but A1 keeps (D562), P201 (white-hot small fire), P209 (high-score
street lamp that never enters), and the three FLAME-T cameras from batch 12.
Flat TSV plus a JSON sidecar with the per-view before/after detail.
"""
import json
from pathlib import Path

ROOT = Path("F:/AI/决赛准备_20261118")
LONG = ROOT / "A长程探索_20261124"
RUN = LONG / "运行"
REPORT = LONG / "报告"

ANCHORS = ["D063", "D424", "D685", "D701", "D562"]
COLUMNS = [
    "id", "dataset", "fire_label", "small_fire", "p_original", "whole_low_chroma",
    "box_low_chroma", "entry_A1", "entry_A3", "argmax_before", "argmax_after",
    "top1_logit_before", "top1_logit_after", "changed_pixels", "changed_fraction",
    "bright_pixels", "p_compressed_A1", "decision_A1", "flip_A1",
    "p_compressed_A2", "decision_A2", "flip_A2", "note",
]


def main():
    study = {json.loads(line)["id"]: json.loads(line) for line in
             (RUN / "A_逐图对照_historical_1200_20261124.jsonl")
             .read_text(encoding="utf-8").splitlines() if line.strip()}
    study_cache = {json.loads(line)["id"]: json.loads(line) for line in
                   (ROOT / "多尺度视图复核_20261124/A_视图分数/out"
                    "/A_21视图分数_20261124.jsonl")
                   .read_text(encoding="utf-8").splitlines() if line.strip()}
    probe = {json.loads(line)["id"]: json.loads(line) for line in
             (RUN / "A_逐图对照_probe_01_20261124.jsonl")
             .read_text(encoding="utf-8").splitlines() if line.strip()}
    batch12 = {json.loads(line)["id"]: json.loads(line) for line in
               (RUN / "A_逐图对照_batch_12_20261124.jsonl")
               .read_text(encoding="utf-8").splitlines() if line.strip()}
    p201 = json.loads((ROOT / "A_C跨场景验证_20261124/补样批次_02_20261124/A/P201_压光_01"
                       "/A_P201_压光_json_20261124.json").read_text(encoding="utf-8"))

    rows = []
    detail = {}

    for image_id in ANCHORS:
        row = study[image_id]
        a1 = row["schemes"]["A1"]
        a2 = row["schemes"]["A2"]
        after_logits = a1["logits_after"]
        note = ("historical false positive suppressed by A1"
                if image_id != "D562" else
                "A1 keeps it, A2 drops it: compression region decides the outcome")
        rows.append({
            "id": image_id, "dataset": "historical_1200", "fire_label": 0,
            "small_fire": 0, "p_original": round(row["p_original"], 6),
            "whole_low_chroma": row["whole_low_chroma"],
            "box_low_chroma": row["box_low_chroma"],
            "entry_A1": int(row["entry"]["A1"]), "entry_A3": int(row["entry"]["A3"]),
            "argmax_before": row["argmax_index"],
            "argmax_after": a1["argmax_index_after"],
            "top1_logit_before": round(max(study_cache[image_id]["logits"]), 6),
            "top1_logit_after": round(max(after_logits), 6),
            "changed_pixels": a1["changed_pixels"],
            "changed_fraction": round(a1["changed_fraction"], 6),
            "bright_pixels": a1["bright_pixels"],
            "p_compressed_A1": round(a1["p_compressed"], 6),
            "decision_A1": a1["decision"], "flip_A1": a1["flip"],
            "p_compressed_A2": round(a2["p_compressed"], 6),
            "decision_A2": a2["decision"], "flip_A2": a2["flip"],
            "note": note,
        })
        detail[image_id] = {
            "p_original": row["p_original"],
            "argmax_before": row["argmax_index"],
            "argmax_after": a1["argmax_index_after"],
            "logits_after": after_logits,
            "logits_before": study_cache[image_id]["logits"],
            "top_before": sorted(range(21),
                                 key=lambda i: -study_cache[image_id]["logits"][i])[:3],
        }

    # P201 / P209 come from their own records
    rows.append({
        "id": "P201", "dataset": "TF1770_white_hot", "fire_label": 1, "small_fire": 1,
        "p_original": round(p201["original"]["score"], 6),
        "whole_low_chroma": round(p201["entry_gate"]["low_chroma_original"], 6),
        "box_low_chroma": None, "entry_A1": 1, "entry_A3": 1,
        "argmax_before": p201["original"]["argmax_index"],
        "argmax_after": p201["compressed"]["argmax_index"],
        "top1_logit_before": round(p201["original"]["max_logit"], 6),
        "top1_logit_after": round(p201["compressed"]["max_logit"], 6),
        "changed_pixels": p201["compression"]["changed_pixels"],
        "changed_fraction": round(p201["compression"]["changed_fraction"], 6),
        "bright_pixels": None,
        "p_compressed_A1": round(p201["compressed"]["score"], 6),
        "decision_A1": p201["decision"]["compressed_prediction"],
        "flip_A1": 0, "p_compressed_A2": None, "decision_A2": None, "flip_A2": None,
        "note": "white-hot small fire; nearly nothing to compress, score rises",
    })
    detail["P201"] = {"logits_after": p201["compressed"]["logits"],
                      "logits_before": p201["original"]["logits"]}

    p209 = probe["P209"]
    rows.append({
        "id": "P209", "dataset": "Commons-RaiseTheSail", "fire_label": 0, "small_fire": 0,
        "p_original": round(p209["p_original"], 6),
        "whole_low_chroma": p209["whole_low_chroma"],
        "box_low_chroma": p209["box_low_chroma"],
        "entry_A1": int(p209["entry"]["A1"]), "entry_A3": int(p209["entry"]["A3"]),
        "argmax_before": p209["argmax_index"], "argmax_after": None,
        "top1_logit_before": None, "top1_logit_after": None, "changed_pixels": None, "changed_fraction": None,
        "bright_pixels": None, "p_compressed_A1": None, "decision_A1": None,
        "flip_A1": None, "p_compressed_A2": None, "decision_A2": None, "flip_A2": None,
        "note": "high-score street lamp; blocked by both the whole-image and box chroma gates",
    })

    for image_id in ("M05", "M06", "M09"):
        row = batch12[image_id]
        a1 = row["schemes"]["A1"]
        rows.append({
            "id": image_id, "dataset": "FLAME-T", "fire_label": 1, "small_fire": 1,
            "p_original": round(row["p_original"], 6),
            "whole_low_chroma": row["whole_low_chroma"],
            "box_low_chroma": row["box_low_chroma"],
            "entry_A1": int(row["entry"]["A1"]), "entry_A3": int(row["entry"]["A3"]),
            "argmax_before": row["argmax_index"],
            "argmax_after": a1["argmax_index_after"],
            "top1_logit_before": round(max(row["schemes"]["A1"]["logits_after"]), 6),
            "top1_logit_after": round(max(a1["logits_after"]), 6),
            "changed_pixels": a1["changed_pixels"],
            "changed_fraction": round(a1["changed_fraction"], 6),
            "bright_pixels": a1["bright_pixels"],
            "p_compressed_A1": round(a1["p_compressed"], 6),
            "decision_A1": a1["decision"], "flip_A1": a1["flip"],
            "p_compressed_A2": round(row["schemes"]["A2"]["p_compressed"], 6),
            "decision_A2": row["schemes"]["A2"]["decision"],
            "flip_A2": row["schemes"]["A2"]["flip"],
            "note": "grey thermal small fire, compression harmless",
        })

    REPORT.mkdir(parents=True, exist_ok=True)
    tsv = REPORT / "A_误差证据表_20261124.tsv"
    with tsv.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("\t".join(COLUMNS) + "\n")
        for row in rows:
            handle.write("\t".join("" if row[column] is None else str(row[column])
                                   for column in COLUMNS) + "\n")
    sidecar = REPORT / "A_误差证据_逐视图_20261124.json"
    sidecar.write_text(json.dumps(detail, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
    print(f"wrote {tsv} rows={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
