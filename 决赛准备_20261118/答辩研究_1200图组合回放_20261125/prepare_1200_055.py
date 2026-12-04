"""Prepare hash-bound, label-blind replay input for the existing 1,200 historical images."""
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
IMAGES = ROOT.parent / "离线火情规则研究_1200张_20261123"
SOURCE = IMAGES / "打榜策略对照_20261123/打榜研究合并标签_1200张_20261123.json"
BASE = ROOT / "多尺度视图复核_20261124/A_视图分数/out/A_21视图分数_20261124.jsonl"
A1 = ROOT / "A长程探索_20261124/运行/A_逐图对照_historical_1200_20261124.jsonl"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def signature(path):
    with path.open("rb") as f:
        return {"path": str(path.resolve()), "sha256": file_digest(f, "sha256").hexdigest()}


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def main():
    label_rows = json.loads(SOURCE.read_text(encoding="utf-8-sig"))["images"]
    base_rows, a_rows = read_rows(BASE), read_rows(A1)
    refs = {r["id"]: r for r in base_rows}
    a_refs = {r["id"]: r for r in a_rows}
    if not len(label_rows) == len(refs) == len(base_rows) == len(a_rows) == len(a_refs) == 1200:
        raise ValueError("Wrong number of rows")
    expected_ids = {r["id"] for r in label_rows}
    if len(expected_ids) != 1200 or expected_ids != refs.keys() or expected_ids != a_refs.keys():
        raise ValueError("Image memberships differ")
    if len({r["sha256"] for r in label_rows}) != 1200:
        raise ValueError("Duplicate original SHA")
    manifest, visual = [], []
    for row in label_rows:
        key, digest = row["id"], row["sha256"]
        cache, a = refs[key], a_refs[key]
        if cache["sha256"] != digest or a["sha256"] != digest:
            raise ValueError(f"{key}: cached identity mismatch")
        if a["p_original"] != cache["score"] or len(cache["boxes"]) != 21 or len(cache["logits"]) != 21:
            raise ValueError(f"{key}: wrong baseline cache")
        target = (IMAGES / row["path"]).resolve()
        if not target.is_relative_to(IMAGES.resolve()) or not target.is_file():
            raise ValueError(f"{key}: invalid image path {target}")
        ident = {"image_id": key, "image_sha256": digest}
        manifest.append({**ident, "path": str(target), "capture_component": row["split"],
                         "source": "historical_1200", "camera_id": None, "event_id": None,
                         "imaging_type": "historical_replay"})
        visual.append({**ident, **{f: cache[f] for f in ("width", "height", "boxes", "logits")},
                       "p": cache["score"], "highest_view_index": cache["argmax_index"],
                       "baseline_visual": int(cache["score"] >= 0.55)})
    out = HERE / "input_055"
    out.mkdir()
    m, v = out / "manifest_blind_20261124.jsonl", out / "visual.jsonl"
    write_rows(m, manifest)
    write_rows(v, visual)
    with (out / "receipt.json").open("x", encoding="utf-8") as file:
        json.dump({
            "status": "ok", "stage": "anchor_input", "members": len(manifest),
            "scope": "Historical replay on the complete archive, with original camera/event metadata unavailable.",
            "inputs": {p.name: signature(p) for p in (SOURCE, BASE, A1, Path(__file__))},
            "outputs": {p.name: signature(p) for p in (m, v)},
        }, file, ensure_ascii=False, indent=2)
    print(f"prepared {len(manifest)} images", Counter(row["fire_label"] for row in label_rows), flush=True)


if __name__ == "__main__":
    main()
