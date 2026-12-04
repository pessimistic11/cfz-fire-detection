"""A25: run the fixed highlight rule over the new independent group.

Unlike the two existing groups, these images have no prior score cache, so the
original 21-view forward is computed here first. Everything else is the same
frozen rule: trigger on p>=0.90 and >=98% low-chroma pixels, then re-score the
full 21 views of the compressed image and output p>=0.55.

Writes out/A_压光逐图_new_20261124.jsonl and out/A_新组运行回执_20261124.json
"""
import json
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageOps

A_ROOT = Path("F:/AI/决赛准备_20261118/三路免训练实验_20261124/A_高光压缩")
sys.path.insert(0, str(A_ROOT / "scripts"))

from a20_highlight_rule_20261124 import (  # noqa: E402
    PACKAGE, T_PURE, T_TRIGGER, LOW_CHROMA_MIN, load_engine, low_chroma_fraction,
    sha256_file, tonemap,
)

NEW = A_ROOT / "new_source"
OUT = A_ROOT / "out"


def read_jsonl(path):
    return [json.loads(line) for line in
            Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main():
    manifest = read_jsonl(NEW / "manifest_blind.jsonl")
    labels = {row["image_id"]: row for row in read_jsonl(NEW / "private_labels.jsonl")}
    VisualInference = load_engine()
    engine = VisualInference(PACKAGE / "02-权重")
    started = time.perf_counter()
    rows = []
    with tempfile.TemporaryDirectory(prefix="cfz_new_") as scratch:
        toned_path = Path(scratch) / "toned.png"
        for record in manifest:
            source = NEW / record["path"]
            if sha256_file(source) != record["image_sha256"]:
                raise SystemExit(f"image changed: {record['image_id']}")
            p_original = engine.score(source)
            baseline = int(p_original >= T_PURE)
            entry = {
                "image_id": record["image_id"],
                "image_sha256": record["image_sha256"],
                "source_group": "new_independent",
                "source_component": record["source_group"],
                "p_original": p_original,
                "p_compressed": None,
                "triggered": False,
                "low_chroma_fraction": None,
                "bright_fraction": None,
                "stage_status": None,
                "baseline_prediction": baseline,
                "candidate_prediction": baseline,
                "reason": None,
            }
            if p_original < T_TRIGGER:
                entry["stage_status"] = "not_triggered_low_score"
                entry["reason"] = "kept_above_055" if baseline else "kept_below_055"
            else:
                with Image.open(source, formats=["JPEG", "PNG"]) as handle:
                    image = ImageOps.exif_transpose(handle).convert("RGB")
                fraction = low_chroma_fraction(image)
                entry["low_chroma_fraction"] = fraction
                if fraction < LOW_CHROMA_MIN:
                    entry["stage_status"] = "not_triggered_chroma"
                    entry["reason"] = "kept_above_055" if baseline else "kept_below_055"
                else:
                    compressed, bright_fraction = tonemap(image)
                    compressed.save(toned_path)
                    p_compressed = engine.score(toned_path)
                    entry["triggered"] = True
                    entry["stage_status"] = "triggered_compressed"
                    entry["p_compressed"] = p_compressed
                    entry["bright_fraction"] = bright_fraction
                    entry["candidate_prediction"] = int(p_compressed >= T_PURE)
                    entry["reason"] = ("dropped_below_055" if entry["candidate_prediction"] == 0
                                       else "kept_above_055")
            label = labels[record["image_id"]]
            entry["truth"] = label["fire_label"]
            entry["small_fire"] = label["small_fire_label"]
            rows.append(entry)
            print(f"  {record['image_id']} {record['source_group']:12s} p={p_original:.4f} "
                  f"{entry['stage_status']}", flush=True)

    out = OUT / "A_压光逐图_new_20261124.jsonl"
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for entry in rows:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    flips = [entry["image_id"] for entry in rows
             if entry["candidate_prediction"] != entry["baseline_prediction"]]
    receipt = {
        "script": "a25_run_new_group_20261124.py",
        "group": "new_independent",
        "rows": len(rows),
        "triggered": sum(1 for entry in rows if entry["triggered"]),
        "flips": flips,
        "seconds": round(time.perf_counter() - started, 3),
        "output": str(out),
        "output_sha256": sha256_file(out),
        "code_sha256": sha256_file(PACKAGE / "01-代码/visual_inference_20261118.py"),
        "weights": {"last.pt": sha256_file(PACKAGE / "02-权重/models/FINAL_VISUAL/last.pt"),
                    "model.safetensors": sha256_file(
                        PACKAGE / "02-权重/vision_weights/model.safetensors")},
        "peak_cuda_reserved_mib": round(engine.peak_reserved_mib(), 1),
    }
    (OUT / "A_新组运行回执_20261124.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False)[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
