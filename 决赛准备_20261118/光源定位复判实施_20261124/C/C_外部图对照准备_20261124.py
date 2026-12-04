"""Prepare blind independent V_official controls and B inputs using the accepted package."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
PARENT = HERE.parents[1]
PACK = PARENT/"打榜最高版候选_20261124/提交材料_20261118"
A = HERE.parent/"A"
sys.path.insert(0,str(A))
sys.path.insert(0,str(PACK/"01-代码"))
from light_recheck import analyze_image
from decision_rule_20261124 import predict_fire
from visual_inference_20261118 import VisualInference, view_boxes

spec=spec_from_file_location("c_metrics", HERE/"C_指标复算_20261124.py")
m=module_from_spec(spec)
spec.loader.exec_module(m)

def prepare(source, out):
    started=perf_counter()
    manifest=source/"manifest_blind.jsonl"
    lock=source/"lock_receipt.json"
    acceptance=PACK/"03-运行说明/SHA256SUMS_20261118.txt"
    protocol=A/"protocol_20261124.json"
    listed={name:sha for sha,name in (ln.strip().split(maxsplit=1) for ln in acceptance.read_text(encoding="utf-8-sig").splitlines() if ln.strip())}
    trusted="6bc7a63cfa0e87bc524a98a0bcbbe7c7e70d4dfc852d0b4e25d55749e572ae7f"
    if m.sha(acceptance)!=trusted:
        raise ValueError("Accepted-package hash manifest mismatch")
    assets=[PACK/r for r in (
        "01-代码/visual_inference_20261118.py", "01-代码/decision_rule_20261124.py",
        "02-权重/models/FINAL_VISUAL/last.pt", "02-权重/vision_weights/model.safetensors",
        "02-权重/pack_config.json", "02-权重/vision_weights/config.json")]
    before={str(path):m.sha(path) for path in assets}
    if any(before[str(p)]!=listed[p.relative_to(PACK).as_posix()] for p in assets):
        raise ValueError("Accepted-package asset mismatch")
    locked=m.load_json(lock)
    if (m.sha(manifest)!=locked["annotations_and_audits"][manifest.name] or
            m.sha(protocol)!=locked["frozen_protocol_sha256"]):
        raise ValueError("Independent manifest/protocol mismatch")
    rows=m.index(m.load_jsonl(manifest))
    if len(rows)!=locked["total"]:
        raise ValueError("Independent membership count mismatch")
    inputs={str(path):m.sha(path) for path in
        [manifest,lock,acceptance,protocol,A/"light_recheck.py",Path(__file__),Path(m.__file__)]}
    inputs.update(before)

    model=VisualInference(PACK/"02-权重")
    torch=model.torch
    logits=[]
    batch_sizes=[]
    def capture(_, __, output):
        batch_sizes.append(len(output))
        logits.extend(output.float().cpu().tolist())
    hook=model.model.register_forward_hook(capture)
    evidence=[]
    controls=[]
    detector=[]
    try:
        for row in rows.values():
            image=(source/row["path"]).resolve()
            if not image.is_relative_to(source.resolve()) or m.sha(image)!=row["image_sha256"]:
                raise ValueError(f"Wrong input image {row['image_id']}")
            logits.clear()
            batch_sizes.clear()
            p=model.score(image)
            if batch_sizes!=[8,8,5]:
                raise ValueError("Frozen batch layout changed")
            with Image.open(image,formats=["JPEG","PNG"]) as f:
                rgb=np.asarray(ImageOps.exif_transpose(f).convert("RGB"))
            height,width=rgb.shape[:2]
            if (width,height)!=(row["width"],row["height"]):
                raise ValueError("Independent image dimensions mismatch")
            b=analyze_image(rgb,view_boxes(width,height),logits,hsv_control=True)
            if b["p"]!=p or b["baseline_visual_hsv"]!=predict_fire(p,image):
                raise ValueError("A and accepted V_official probabilities/HSV disagree")
            evidence.append({**row,**b})
            identity={field:row[field] for field in ("image_id","image_sha256")}
            controls.append({**identity,"p":p,"visual":b["baseline_visual"],"hsv":b["baseline_visual_hsv"],
                             "boxes":b["boxes"],"logits":b["logits"],"highest_view_index":b["highest_view_index"]})
            if b["baseline_visual"]:
                detector.append({**row,**{k:b[k] for k in ("p","highest_view_index","whole_crop","context_crop")}})
    finally:
        hook.remove()
    if any(m.sha(Path(path))!=sha for path,sha in inputs.items()):
        raise ValueError("A bound input changed during forward")
    out.mkdir(parents=True)
    for path,records in (("controls.jsonl",controls),("evidence.jsonl",evidence),("detector_manifest_blind.jsonl",detector)):
        m.dump_rows(out/path,records)
    m.dump(out/"receipt.json",{
        "members":len(rows),"triggered":len(detector),"expected_b_views":sum(1+(r["context_crop"] is not None) for r in detector),
        "inputs":inputs,"image_root":str(source.resolve()),"input_manifest_sha256":m.sha(manifest),
        "protocol_sha256":m.sha(protocol),"outputs":{p.name:m.sha(p) for p in out.glob("*.jsonl")},
        "torch":torch.__version__,"gpu":torch.cuda.get_device_name(),"peak_reserved_MiB":model.peak_reserved_mib(),
        "seconds":perf_counter()-started})
    print(f"{len(rows)} images, {len(detector)} detector inputs")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    prepare(args.source,args.out)

