"""为 A 的小批12历史对照保留逐图身份并补齐 C 的输入字段。"""
from pathlib import Path
import sys

root, destination = map(Path, sys.argv[1:])
sys.path.insert(0, str(root / "C"))
from c_cross_scene import checked_rows, indexed, pass_receipt, pinned, read_json, rows, signature, write_rows

source = root / "数据/小批12_20261124"
a_root = root / "A/out"
manifest_path = source / "manifest_blind.jsonl"
labels_path = source / "private_labels.jsonl"
run_path = a_root / "A_小批12_回执.json"
table_path = a_root / "A_小批12_触发表.json"
a_run = read_json(run_path)
expectations = {
    "manifest": pinned(manifest_path, "66a38f28c16a0e47b5f87d20d70db021bf47539f1943c1a1d5e2b9a9589592e2"),
    "labels": pinned(labels_path, "f4ea4dc5e9196e59c266a3b89318cac81298ea3b5f44368b563400143be895c2"),
    "cache": pinned(Path(a_run["cache"]["path"]), "bb23758ee72803b935b846d643e287fc505e60512b10babf5db1c98be6fd3805"),
    "current_a_table": pinned(table_path, "2adfb3c7cb70e1dd23aed3b97b14024bb020c6505e81dc2d9f0005c1c0ca374d"),
    "a_run": signature(run_path),
    "a_dedup": signature(source / "dedup_20261124.json"),
    "a_selection": signature(source / "selection_receipt_20261124.json"),
}
table = read_json(table_path)
if (a_run["manifest_sha256"] != expectations["manifest"]["sha256"]
    or a_run["labels_sha256"] != expectations["labels"]["sha256"]
    or a_run["cache"]["sha256"] != expectations["cache"]["sha256"]
    or table["cache_sha256"] != expectations["cache"]["sha256"]
    or table["labels_sha256"] != expectations["labels"]["sha256"]
    or a_run["images"] != 10):
    raise ValueError("A 回执、当前触发表与锁定文件不一致")
# The final A table was regenerated from the same pinned cache. C reads that cache.
prep = root.parent
package = prep / "打榜最高版候选_20261124/提交材料_20261118"
for key, path, expected in (
    ("visual_code", package / "01-代码/visual_inference_20261118.py", a_run["code_sha256"]),
    ("visual_checkpoint", package / "02-权重/models/FINAL_VISUAL/last.pt", a_run["weights"]["last.pt"]),
    ("visual_backbone", package / "02-权重/vision_weights/model.safetensors", a_run["weights"]["model.safetensors"]),
):
    expectations[key] = pinned(path, expected)

dataset49 = prep / "光源定位复判实施_20261124/C/independent_01"
reference_sets = {
    "external49": dataset49 / "manifest_blind.jsonl",
    "previous9": prep / "三路免训练实验_20261124/A_高光压缩/new_source/manifest_blind.jsonl",
    "crossscene35": root / "数据/manifest_blind_20261124.jsonl",
    "probe01": root / "补样批次_02_20261124/数据/探查01/manifest_blind_20261124.jsonl",
}
lookup = {}
for name, path in reference_sets.items():
    expectations[name] = signature(path)
    lookup[name] = {row["image_sha256"]: row["image_id"] for row in rows(path)}
manifest = indexed(rows(manifest_path), "A 锁定盲清单", image_unique=True)
labels = checked_rows(labels_path, manifest, "A 锁定标签")
if len(manifest) != 10:
    raise ValueError("小批12实际冻结 10 张")
camera_map = dict(zip(("M05", "M06", "M07", "M08", "M09"),
                      ("Point F/Tau", "Point A/Tau", "Point D/Tau", "Point B/Tau", "Point C/Tau")))
mapped, mapped_labels, shared = [], [], {}
new_sources = []
for image_id, row in manifest.items():
    pinned(source / row["path"], row["image_sha256"])
    group = row["source_group"]
    label = labels[image_id]
    role = row["member_role"]
    copies = {name: values[row["image_sha256"]] for name, values in lookup.items() if row["image_sha256"] in values}
    if copies:
        shared[image_id] = copies
    if role == "new_light_source" and not copies:
        new_sources.append(image_id)
    if group.startswith("NIRPed-"):
        source_name, event, camera, component = group, None, "NIRPed-vehicle", group
    elif group == "FLAME-T-prescribed-burn":
        source_name, event, camera = "FLAME-T", group, camera_map[image_id]
        component = f"{group}/{camera}"
    elif group == "FIRESENSE-posVideo2":
        source_name, event, camera, component = "FIRESENSE", group, "FIRESENSE-posVideo2-fixed", group
    else:
        raise ValueError(f"unexpected acquisition group {group}")
    mapped.append({**row, "source": source_name, "event_id": event, "camera_id": camera,
                   "capture_component": component, "imaging_type": row["imaging"]})
    attribution = {"M03": "vehicle_headlights_and_streetlights", "M04": "vehicle_headlights_and_streetlights",
                   "M10": "bright_window"}.get(image_id)
    mapped_labels.append({"image_id": image_id, "image_sha256": row["image_sha256"],
                          "fire_label": label["fire_label"], "small_fire_label": label["small_fire_label"],
                          "fire_with_light": label["fire_with_lit_light"], "light_attribution": attribution})
if set(shared) != {f"M{i:02d}" for i in range(5, 11)} or new_sources != ["M01", "M02"]:
    raise ValueError("A handoff's historical identities or new-source rows changed")
destination.mkdir(parents=True, exist_ok=False)
write_rows(destination / "manifest_blind_20261124.jsonl", mapped)
write_rows(destination / "labels_20261124.jsonl", mapped_labels)
pass_receipt(destination, "match_historical_small12", inputs=expectations,
             historical_scope=True, members=10, shared_exact_by_sha=shared,
             reused_capture_members=["M03", "M04"], new_source_members=new_sources,
             old_a_table_sha256=a_run["table"]["sha256"],
             current_a_table_sha256=expectations["current_a_table"]["sha256"],
             a_visual_forward_reused=True)
