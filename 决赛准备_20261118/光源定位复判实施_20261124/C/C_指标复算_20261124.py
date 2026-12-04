"""Prepare C's historical controls and compare a frozen candidate by image identity."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import exp, isfinite
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT.parent / "离线火情规则研究_1200张_20261123"
SHARED = ROOT / "免训练优化_20261123/A_证据恢复/out"
VIEWS = ROOT / "多尺度视图复核_20261124/A_视图分数/out/A_21视图分数_20261124.jsonl"
LABELS = SHARED / "A_共享输入_D组标签_20261123.json"
STUDY_MANIFEST = STUDY / "标注样本清单_1200张_20261123.json"
OLD_RULE = ROOT / "打榜最高版候选_20261124/提交材料_20261118/01-代码/decision_rule_20261124.py"
PROTOCOL = HERE.parent / "A/protocol_20261124.json"
PRIOR_F1 = 0.6787303471
THRESHOLD = 0.55

def sha(path):
    return sha256(path.read_bytes()).hexdigest()

def load_json(path):
    return json.loads(path.read_bytes())

def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]

def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def dump_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

def index(rows, id_field="image_id", sha_field="image_sha256"):
    found = {}
    ids = set()
    hashes = set()
    for row in rows:
        image_id, digest = row[id_field], row[sha_field]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid SHA-256 for {image_id}")
        if image_id in ids or digest in hashes:
            raise ValueError(f"Duplicate image ID or SHA-256: {image_id}")
        ids.add(image_id)
        hashes.add(digest)
        found[(image_id, digest)] = row
    return found

def compare_members(first, second, label):
    if first.keys() != second.keys():
        missing = sorted(first.keys() - second.keys())
        extra = sorted(second.keys() - first.keys())
        raise ValueError(f"{label}: missing {missing[:6]} ({len(missing)}), extra {extra[:6]} ({len(extra)})")

def historical(out):
    started = perf_counter()
    expected = {
        LABELS: "837a6be7e7816b8bfaac825b1a7f20af306ffce8d1f81200ebf8a36e022025b8",
        VIEWS: "3a7a6492acd3fae982cdefe74f1c51b797f3e76b6fa7db1ff45c444092111cec",
    }
    assert all(sha(path) == h for path, h in expected.items()), "Historical source hash changed"
    protocol = load_json(PROTOCOL)
    digest_path = PROTOCOL.with_suffix(".sha256")
    assert sha(PROTOCOL) in digest_path.read_text(encoding="utf-8-sig").split(), "Protocol hash changed"
    assert protocol["visual"]["fire_p_min_inclusive"] == THRESHOLD
    all_d = index(load_json(LABELS)["records"], "id", "sha256")
    assert len(all_d) == 800
    labels = {key: r for key, r in all_d.items() if r["label_source"] == "human" and type(r["fire_label"]) is int and r["fire_label"] in (0,1)}
    assert len(labels) == 284
    cache = index(load_jsonl(VIEWS), "id", "sha256")
    assert len(cache) == 1200
    assert all_d.keys() <= cache.keys(), "D member missing in cache or different hash"
    manifest = index(load_json(STUDY_MANIFEST)["images"], "id", "sha256")
    compare_members(manifest, cache, "historical manifest vs cache")
    rule_spec = spec_from_file_location("cfz_hsv_reference", OLD_RULE)
    rule = module_from_spec(rule_spec)
    rule_spec.loader.exec_module(rule)
    blind, controls, private = [], [], []
    for key, label in sorted(labels.items()):
        view, original = cache[key], manifest[key]
        image = STUDY / original["path"]
        if original["path"] != label["path"] or sha(image) != key[1]:
            raise ValueError(f"{key[0]} original image mismatch")
        with Image.open(image, formats=["JPEG","PNG"]) as source:
            size = ImageOps.exif_transpose(source).size
        if size != (view["width"],view["height"]) or size != (original["width"],original["height"]):
            raise ValueError(f"{key[0]} size mismatch")
        boxes, logits = view["boxes"],view["logits"]
        if len(boxes) != 21 or len(logits) != 21 or not all(isfinite(x) for x in logits) or boxes[0] != [0, 0, *size]:
            raise ValueError(f"{key[0]} invalid cache")
        for left, top, right, bottom in boxes:
            if not (0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]):
                raise ValueError(f"{key[0]} invalid box")
        highest = max(range(21), key=logits.__getitem__)
        peak = logits[highest]
        p = 1 / (1 + exp(-peak)) if peak >= 0 else exp(peak) / (1 + exp(peak))
        if highest != view["argmax_index"] or peak != view["max_logit"] or p != view["score"]:
            raise ValueError(f"{key[0]} cache score mismatch")
        identity = dict(zip(("image_id","image_sha256"),key))
        blind.append({**identity, "path":original["path"], "source_group":"historical_D_camera_unknown","width":size[0],"height":size[1]})
        controls.append({**identity,"p":p,"highest_view_index":highest,"boxes":boxes,"logits":logits,
                         "visual":int(p >= THRESHOLD), "hsv":rule.predict_fire(p, image)})
        private.append({**identity,"fire_label":label["fire_label"],"small_fire_label":label["small_fire_label"],
                        "label_source":"existing_human_binary","weight_ratio":label["human_sampling_weight_ratio"],
                        "source_group":"historical_D_camera_unknown","color_group":original["color_group"],
                        "natural_bw_or_ir":None,"light_attribution":None})
    paired = list(zip(private, controls))
    summary = {name:metrics(paired,name) for name in ("visual","hsv")}
    assert [summary["visual"]["unweighted"][n] for n in ("tp","fp","fn","tn")] == [52,43,5,184]
    assert [summary["hsv"]["unweighted"][n] for n in ("tp","fp","fn","tn")] == [52,21,5,206]
    assert abs(summary["hsv"]["weighted"]["f1"] - PRIOR_F1) < 1e-10
    out.mkdir(parents=True)
    (out/"private_labels").mkdir()
    dump_rows(out/"manifest_blind.jsonl",blind)
    dump_rows(out/"controls.jsonl",controls)
    dump_rows(out/"private_labels/labels.jsonl",private)
    assets = [LABELS,VIEWS,STUDY_MANIFEST,OLD_RULE,PROTOCOL,Path(__file__).resolve()]
    dump(out/"baseline_receipt.json",{"scope":"historical D diagnostics", "image_root":str(STUDY),"members":len(labels),
         "triggered":sum(r["visual"] for r in controls),"nontriggered_true_fire":[r["image_id"] for r,b in paired if r["fire_label"] == 1 and b["visual"] == 0],
         "metrics":summary,"inputs":{str(f):sha(f) for f in assets},
         "outputs":{str(f.relative_to(out)):sha(f) for f in out.rglob("*.jsonl")},"seconds":perf_counter()-started})
    print(json.dumps(summary, indent=2))

def metrics(paired, prediction):
    counts = Counter()
    weighted = Counter()
    small_total = small_hits = uncertain = 0
    for label, row in paired:
        truth = label["fire_label"]
        pred = row[prediction]
        if type(pred) is not int or pred not in (0,1):
            raise ValueError(f"Invalid prediction {pred!r}")
        if truth is None:
            uncertain += 1
            continue
        if type(truth) is not int or truth not in (0,1):
            raise ValueError(f"Invalid label {truth!r}")
        weight = Fraction(*(label.get("weight_ratio") or [1,1]))
        if weight <= 0:
            raise ValueError("Invalid sampling weight")
        cell = {(1,1):"tp",(0,1):"fp",(1,0):"fn",(0,0):"tn"}[(truth,pred)]
        counts[cell] += 1
        weighted[cell] += weight
        if truth == 1 and label.get("small_fire_label") == 1:
            small_total += 1
            small_hits += pred
    return {"unweighted":summarize(counts),"weighted":summarize(weighted),
            "small_hits":small_hits,"small_total":small_total,"uncertain":uncertain}

def summarize(cells):
    tp,fp,fn,tn = (cells[k] for k in ("tp","fp","fn","tn"))
    def ratio(a,b):
        return float(a/b) if b else None
    return {"tp":float(tp) if isinstance(tp,Fraction) else tp,
            "fp":float(fp) if isinstance(fp,Fraction) else fp,
            "fn":float(fn) if isinstance(fn,Fraction) else fn,
            "tn":float(tn) if isinstance(tn,Fraction) else tn,
            "precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn),"f1":ratio(2*tp,2*tp+fp+fn)}

def evaluate(base, candidate, receipt, out):
    started = perf_counter()
    manifest_path = base/"manifest_blind.jsonl"
    labels_path = base/"private_labels/labels.jsonl"
    controls_path = base/"controls.jsonl"
    baseline_receipt = base/"baseline_receipt.json"
    manifest = index(load_jsonl(manifest_path))
    labels = index(load_jsonl(labels_path))
    controls = index(load_jsonl(controls_path))
    for path in (manifest_path,labels_path,controls_path):
        recorded = load_json(baseline_receipt)["outputs"][path.relative_to(base).as_posix().replace("/", "\\") if path == labels_path else path.name]
        if sha(path) != recorded:
            raise ValueError(f"Baseline file changed: {path}")
    binding = load_json(receipt)
    required = {"candidate_sha256":sha(candidate), "manifest_sha256":sha(manifest_path), "protocol_sha256":sha(PROTOCOL)}
    if any(binding.get(field) != expected for field,expected in required.items()):
        raise ValueError("Candidate receipt does not bind frozen protocol, image manifest and candidate JSONL")
    final = index(load_jsonl(candidate))
    compare_members(manifest,labels,"manifest vs labels")
    compare_members(manifest,controls,"manifest vs controls")
    compare_members(manifest,final,"manifest vs candidate")
    grouped = defaultdict(list)
    pairs, flips = [], []
    for key in sorted(manifest):
        label,control,result = labels[key],controls[key],final[key]
        pred = result["prediction"]
        if type(pred) is not int or pred not in (0,1) or pred > control["visual"]:
            raise ValueError(f"{key[0]} violates frozen alert trigger")
        row = {**control, "candidate":pred, "reason":result["reason"]}
        pairs.append((label,row))
        for field in ("source_group","color_group","light_attribution","natural_bw_or_ir","fire_with_light"):
            grouped[f"{field}={label.get(field)}"].append((label,row))
        if pred != control["hsv"] or pred != control["visual"]:
            flips.append({**result, "fire_label":label["fire_label"],"small_fire_label":label["small_fire_label"],
                          "visual":control["visual"],"hsv":control["hsv"],"p":control["p"],
                          "source_group":label["source_group"],"light_attribution":label.get("light_attribution")})
    options = ("visual","hsv","candidate")
    summary = {name:metrics(pairs,name) for name in options}
    breakdown = {g:{name:metrics(rows,name) for name in options} for g,rows in sorted(grouped.items())}
    old_blocked = [b for a,b in pairs if a["fire_label"] == 0 and b["visual"] == 1 and b["hsv"] == 0]
    old_remaining = [b for a,b in pairs if a["fire_label"] == 0 and b["hsv"] == 1]
    new_missed = [b["image_id"] for a,b in pairs if a["fire_label"] == 1 and b["hsv"] == 1 and b["candidate"] == 0]
    new_small_missed = [b["image_id"] for a,b in pairs if a["fire_label"] == 1 and a["small_fire_label"] == 1 and b["hsv"] == 1 and b["candidate"] == 0]
    out.mkdir(parents=True)
    dump_rows(out/"paired_flips.jsonl",flips)
    dump(out/"evaluation.json",{"metrics":summary,"breakdown":breakdown,"old_blocked_count":len(old_blocked),
         "old_blocked_still_suppressed":[b["image_id"] for b in old_blocked if b["candidate"] == 0],
         "old_blocked_ge_099":[{"image_id":b["image_id"],"prediction":b["candidate"],"reason":b["reason"]} for b in old_blocked if b["p"] >= .99],
         "old_remaining_count":len(old_remaining),"old_remaining_now_suppressed":[b["image_id"] for b in old_remaining if b["candidate"] == 0],
         "additional_true_fire_missed":new_missed,"additional_small_fire_missed":new_small_missed})
    dump(out/"evaluation_receipt.json",{"inputs":{str(p):sha(p) for p in [manifest_path,labels_path,controls_path,candidate,receipt,PROTOCOL,Path(__file__).resolve()]},
         "outputs":{p.name:sha(p) for p in out.iterdir()},"seconds":perf_counter()-started})

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("historical")
    prepare.add_argument("out",type=Path)
    review = sub.add_parser("evaluate")
    for name in ("base","candidate","receipt","out"):
        review.add_argument(name,type=Path)
    args = parser.parse_args()
    if args.command == "historical":
        historical(args.out)
    else:
        evaluate(args.base,args.candidate,args.receipt,args.out)

