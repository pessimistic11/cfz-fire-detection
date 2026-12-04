"""A16: pre-flight the cache against B's own reader requirements.

B's `audit_view_cache` and `view_receipt` impose exact expectations. Rather than
let B discover a mismatch mid-run, this script replays those expectations using
B's own `multiscale_rule` module (pure functions only, no labels, no evaluation):

  * the receipt must contain, as any nested string, the SHA-256 of the cache, the
    sealed forward and both weights;
  * rows must not carry any label field;
  * ids must be exactly D001..D800 and R001..R400;
  * boxes must equal the sealed `view_boxes(width, height)` exactly;
  * B's `summarize_views` must reproduce my max_logit, score and t0 label.

Writes A_B兼容性预检_20261124.json
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

A_ROOT = Path("F:/AI/决赛准备_20261118/多尺度视图复核_20261124/A_视图分数")
OUT = A_ROOT / "out"
B_DIR = Path("F:/AI/决赛准备_20261118/多尺度视图复核_20261124/B_规则与指标")
SEALED = Path("F:/AI/决赛准备_20261118/免训练优化_20261123/D_复核交付/H0_封存技术包")
CACHE = OUT / "A_21视图分数_20261124.jsonl"
RECEIPT = OUT / "A_21视图分数回执_20261124.json"
T0 = 0.014730332884937525


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strings(value):
    if isinstance(value, str):
        yield value.lower()
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)


def main():
    sys.path.insert(0, str(B_DIR))
    import multiscale_rule as rule  # B's authoritative implementation

    forward = SEALED / "01-代码" / "visual_inference_20261118.py"
    spec = importlib.util.spec_from_file_location("sealed_forward", forward)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    required = [sha256_file(CACHE), sha256_file(forward),
                sha256_file(SEALED / "02-权重/models/FINAL_VISUAL/last.pt"),
                sha256_file(SEALED / "02-权重/vision_weights/model.safetensors")]
    receipt_strings = set(strings(json.loads(RECEIPT.read_text(encoding="utf-8"))))
    binding = {value: value in receipt_strings for value in required}

    rows = [json.loads(line) for line in CACHE.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = {row["id"] for row in rows}
    expected_ids = {f"D{i:03d}" for i in range(1, 801)} | {f"R{i:03d}" for i in range(1, 401)}
    label_fields = {"label", "fire_label", "small_fire_label", "label_source"}
    leaked = [row["id"] for row in rows if label_fields & set(row)]

    box_failures, score_failures = [], []
    for row in rows:
        expected_boxes = module.view_boxes(row["width"], row["height"])
        if [tuple(box) for box in row["boxes"]] != expected_boxes:
            box_failures.append(row["id"])
            continue
        evidence = rule.summarize_views(row["boxes"], row["logits"])
        if (evidence.score != row["score"] or evidence.max_logit != row["max_logit"]
                or int(evidence.score >= rule.T0) != row["prediction_at_t0"]):
            score_failures.append({"id": row["id"], "b_score": evidence.score,
                                   "a_score": row["score"]})

    adjacent = {small: rule.geometry(module.view_boxes(100, 100))[small] for small in rule.SMALL}
    payload = {
        "script": "a16_preflight_for_b_20261124.py",
        "b_rule_module": str(Path(rule.__file__)),
        "b_rule_sha256": sha256_file(Path(rule.__file__)),
        "receipt_binding": binding,
        "receipt_binding_ok": all(binding.values()),
        "rows": len(rows),
        "ids_match_expected_1200": ids == expected_ids,
        "label_fields_present": leaked[:5],
        "label_free": not leaked,
        "box_failures": box_failures[:5],
        "box_failure_count": len(box_failures),
        "score_failures": score_failures[:5],
        "score_failure_count": len(score_failures),
        "geometry_probe_100px": {str(k): list(v) for k, v in adjacent.items()},
        "pass": (all(binding.values()) and ids == expected_ids and not leaked
                 and not box_failures and not score_failures),
    }
    (OUT / "A_B兼容性预检_20261124.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in
                      ("receipt_binding_ok", "rows", "ids_match_expected_1200",
                       "label_free", "box_failure_count", "score_failure_count", "pass")},
                     ensure_ascii=False))
    return 0 if payload["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
