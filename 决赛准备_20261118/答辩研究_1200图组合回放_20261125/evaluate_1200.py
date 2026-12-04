"""Score the historical replay by joining frozen stages and labels on ID and SHA."""
from collections import Counter
import json
from pathlib import Path

from prepare_1200_055 import A1, HERE, ROOT, SOURCE, read_rows, signature

SCHEMES = ("visual", "A1", "light", "C", "A1_plus_C")


def indexed(rows, key, label):
    out = {row[key]: row for row in rows}
    if len(out) != 1200:
        raise ValueError(f"{label}: expected 1,200 unique IDs, got {len(out)}")
    return out


def verify(path):
    receipt = json.loads(path.read_text(encoding="utf-8-sig"))
    if receipt.get("status") != "ok":
        raise ValueError(f"{path}: completion receipt missing")
    for item in receipt["outputs"].values():
        if signature(Path(item["path"]))["sha256"] != item["sha256"]:
            raise ValueError(f"{item['path']}: receipt hash mismatch")
    return receipt


def measure(rows, scheme):
    tp = sum(row["label"] == 1 and row[scheme] for row in rows)
    fp = sum(row["label"] == 0 and row[scheme] for row in rows)
    fn = sum(row["label"] == 1 and not row[scheme] for row in rows)
    tn = sum(row["label"] == 0 and not row[scheme] for row in rows)
    denominator = 2 * tp + fp + fn
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "f1": 2 * tp / denominator if denominator else None,
        "scored": tp + fp + fn + tn,
        "small_hits": sum(row["small_fire"] == 1 and row[scheme] for row in rows),
        "small_total": sum(row["small_fire"] == 1 for row in rows),
        "alerts_all": sum(row[scheme] for row in rows),
    }


def summarize(rows):
    return {"images": len(rows), "uncertain": sum(r["label"] not in (0, 1) for r in rows),
            "metrics": {s: measure(rows, s) for s in SCHEMES},
            "A1_eligible": sum(r["A1_eligible"] for r in rows),
            "C_invoked_after_A1": sum(r["C_invoked_after_A1"] for r in rows),
            "dropped_reference_no_fire": sum(r["visual"] and not r["A1_plus_C"] and r["label"] == 0 for r in rows),
            "dropped_reference_fire": sum(r["visual"] and not r["A1_plus_C"] and r["label"] == 1 for r in rows)}


def main():
    n3 = HERE / "n3_055"
    light = HERE / "light_055"
    previous_path = ROOT / "CFZ答辩AC组合回放_20261124.json"
    old_label_path = ROOT / "光源定位复判实施_20261124/C/historical_D/private_labels/labels.jsonl"
    old_labels = {x["image_id"]: x for x in read_rows(old_label_path)}
    prior = json.loads(previous_path.read_text(encoding="utf-8-sig"))["groups"]["historical_D"]
    light_receipt = verify(light / "receipt.json")
    verify(n3 / "receipt.json")
    input_receipt = verify(HERE / "input_055/receipt.json")
    for item in input_receipt["inputs"].values():
        if signature(Path(item["path"]))["sha256"] != item["sha256"]:
            raise ValueError(f"{item['path']}: upstream hash mismatch")
    labels = indexed(json.loads(SOURCE.read_text(encoding="utf-8-sig"))["images"], "id", "labels")
    a1 = indexed(read_rows(A1), "id", "A1")
    c = indexed(read_rows(n3 / "C_predictions.jsonl"), "image_id", "C")
    if labels.keys() != a1.keys() or labels.keys() != c.keys():
        raise ValueError("Different image manifests in the three inputs")
    rows = []
    for i, record in labels.items():
        a, b = a1[i], c[i]
        digest = record["sha256"]
        if a["sha256"] != digest or b["image_sha256"] != digest or a["p_original"] != b["p_original"]:
            raise ValueError(f"{i}: source identity or score mismatch")
        visual = b["pure_055"]
        a1_stage = a["schemes"]["A1"]
        a1_decision = a1_stage["decision"] if a1_stage["entry"] else visual
        if not a1_stage["entry"] and a1_stage["decision"] is not None:
            raise ValueError(f"{i}: expected no replacement decision outside A1 scope")
        light_decision, c_decision = b["light"], b["C"]
        if any(type(f) not in (bool, int) or f not in (0, 1)
               for f in (visual, a1_decision, light_decision, c_decision)):
            raise ValueError(f"{i}: non-binary stage")
        if a1_decision > visual or c_decision > visual or light_decision > c_decision:
            raise ValueError(f"{i}: stage made an incompatible transition")
        row = {
            "id": i, "sha256": digest, "split": record["split"], "label_source": record["label_source"],
            "label": record["fire_label"], "small_fire": record["small_fire_label"],
            "p": a["p_original"], "visual": visual, "A1": a1_decision, "light": light_decision,
            "C": c_decision, "A1_plus_C": int(a1_decision and c_decision),
            "A1_eligible": bool(a["schemes"]["A1"]["entry"]),
            "C_invoked_after_A1": bool(a1_decision and not light_decision),
            "stage": {
                "A1": a["schemes"]["A1"]["status"], "light": b["light_reasons"],
                "C": b["n3_reason"],
            },
        }
        if i in old_labels:
            if old_labels[i]["image_sha256"] != digest or old_labels[i]["fire_label"] != row["label"]:
                raise ValueError(f"{i}: older 284 subset has a different identity or label")
        rows.append(row)

    old_rows = [r for r in rows if r["id"] in old_labels]
    if len(old_rows) != 284:
        raise ValueError(f"Expected 284 overlap, got {len(old_rows)}")
    changed = {row["id"] for row in old_rows if row["A1_plus_C"] != row["visual"]}
    expected_changed = {r["image_id"] for r in prior["changes_from_pure_055"]}
    if changed != expected_changed:
        raise ValueError(f"Old paired flip set differs: {changed ^ expected_changed}")
    for old, new in [("pure_055", "visual"), ("A", "A1"), ("light", "light"),
                     ("C", "C"), ("A_then_C", "A1_plus_C")]:
        m = measure(old_rows, new)
        if any(m[k] != prior["unweighted"][old][k] for k in ("tp", "fp", "fn", "tn")):
            raise ValueError(f"Old 284 group mismatch for {new}")

    output = HERE / "result_1200.json"
    sources = [SOURCE, A1, previous_path, old_label_path, Path(__file__),
               HERE / "input_055/receipt.json", light / "receipt.json", n3 / "receipt.json"]
    result = {
        "scope": "Historical 1,200-image replay. Frozen 21-view scores and A1 are reused; light and N3 re-run.",
        "stages": {"light_receipt": light_receipt["outputs"], "n3_receipt_path": str(n3 / "receipt.json")},
        "source_files": [signature(p) for p in sources],
        "full": summarize(rows), "same_historical_284": summarize(old_rows),
        "additional_human_review": summarize([r for r in rows if r["label_source"] == "human"
                                              and r["id"] not in old_labels]),
        "by_reference_label_source": {
            name: summarize([r for r in rows if r["label_source"] == name])
            for name in ["human", "ai_only"]},
        "changes": [r for r in rows if r["visual"] != r["A1_plus_C"]], "rows": rows,
    }
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(result["full"], ensure_ascii=False), flush=True)
    print("Result and overlap audited", output, flush=True)


if __name__ == "__main__":
    main()
