"""A38: final trigger table, rebuilt from the single forward's cache.

The model is NOT run again. This adds camera attribution so the table can report
independent cameras separately from independent events: the five FLAME-T members
are five different physical camera points (A/B/C/D/F, Tau sensor) of one
prescribed burn, so events = 1 while cameras = 5.

Camera attribution is read from the 49-image set's private labels (the source of
these reference members) and recorded as derived metadata, not as a change to the
frozen batch label file.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path("F:/AI/决赛准备_20261118/A_C跨场景验证_20261124")
BATCH = ROOT / "数据" / "小批12_20261124"
OUT = ROOT / "A" / "out"
C49 = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/independent_01")
T = 0.55
TRIGGER_P = 0.90
LOW_CHROMA_MIN = 0.98


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    cache = {row["id"]: row for row in read_jsonl(OUT / "A_小批12_基础缓存.jsonl")}
    labels = {row["image_id"]: row for row in read_jsonl(BATCH / "private_labels.jsonl")}
    c49 = {}
    for row in read_jsonl(C49 / "private_labels" / "labels.jsonl"):
        c49[row["image_sha256"]] = row

    rows = []
    for image_id, entry in sorted(cache.items()):
        label = labels[image_id]
        reference = c49.get(entry["sha256"])
        event = label["source_group"]
        if reference is not None:
            camera = reference["source_unit"]
            event = ("FLAME-T-prescribed-burn" if reference["dataset"] == "FLAME-T"
                     else f"FIRESENSE-{reference['source_unit']}")
        else:
            camera = f"NIRPed vehicle camera, {event.replace('NIRPed-', '')} night"
        triggered = int(entry["score"] >= TRIGGER_P
                        and entry["low_chroma_fraction"] >= LOW_CHROMA_MIN)
        rows.append({
            "image_id": image_id,
            "member_role": label["member_role"],
            "dataset": "NIRPed" if label["imaging"] == "real_near_infrared"
                       else ("FLAME-T" if label["imaging"] == "real_grey_thermal" else "FIRESENSE"),
            "event": event,
            "camera": camera,
            "imaging": label["imaging"],
            "fire_label": label["fire_label"],
            "small_fire_label": label["small_fire_label"],
            "fire_with_lit_light": label["fire_with_lit_light"],
            "p_original": entry["score"],
            "low_chroma_fraction": entry["low_chroma_fraction"],
            "baseline_prediction_at_0.55": entry["prediction_at_t0"],
            "triggered": triggered,
            "trigger_reason": ("triggered" if triggered else
                               "p_below_0.90" if entry["score"] < TRIGGER_P
                               else "low_chroma_below_0.98"),
        })

    triggered = [row for row in rows if row["triggered"]]
    by_reason = {}
    for row in rows:
        by_reason[row["trigger_reason"]] = by_reason.get(row["trigger_reason"], 0) + 1

    summary = {
        "batch_images": len(rows),
        "triggered_total": len(triggered),
        "triggered_light_false_positive": sum(1 for row in triggered if row["fire_label"] == 0),
        "triggered_grey_true_fire": sum(1 for row in triggered
                                        if row["imaging"] == "real_grey_thermal"
                                        and row["fire_label"] == 1),
        "triggered_small_fire": sum(1 for row in triggered if row["small_fire_label"] == 1),
        "triggered_fire_with_lit_light": sum(1 for row in triggered
                                             if row["fire_with_lit_light"]),
        "triggered_independent_cameras": sorted({row["camera"] for row in triggered}),
        "triggered_independent_camera_count": len({row["camera"] for row in triggered}),
        "triggered_independent_events": sorted({row["event"] for row in triggered}),
        "triggered_independent_event_count": len({row["event"] for row in triggered}),
        "trigger_reasons": by_reason,
        "non_triggered_by_category": {},
    }
    for category, predicate in (
            ("light_no_fire", lambda row: row["fire_label"] == 0),
            ("grey_true_fire", lambda row: row["imaging"] == "real_grey_thermal"
             and row["fire_label"] == 1),
            ("fire_with_lit_light", lambda row: row["fire_with_lit_light"])):
        subset = [row for row in rows if predicate(row)]
        summary["non_triggered_by_category"][category] = {
            "members": len(subset),
            "triggered": sum(1 for row in subset if row["triggered"]),
            "detail": [{"image_id": row["image_id"], "p": round(row["p_original"], 6),
                        "low_chroma_fraction": row["low_chroma_fraction"],
                        "reason": row["trigger_reason"]}
                       for row in subset if not row["triggered"]],
        }

    payload = {
        "script": "a38_final_trigger_table_20261124.py",
        "model_forwards": 1,
        "note": "rebuilt from the single forward cache in A_小批12_基础缓存.jsonl; no second "
                "forward, no compression",
        "rule": {"trigger_p_min": TRIGGER_P, "low_chroma_fraction_min": LOW_CHROMA_MIN},
        "cache_sha256": sha256_file(OUT / "A_小批12_基础缓存.jsonl"),
        "labels_sha256": sha256_file(BATCH / "private_labels.jsonl"),
        "summary": summary,
        "rows": rows,
    }
    path = OUT / "A_小批12_触发表.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("table sha256", sha256_file(path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
