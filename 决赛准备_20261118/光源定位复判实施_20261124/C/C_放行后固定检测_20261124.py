"""Run the frozen B detector against the two approved, label-free C evaluation queues."""
import argparse
from collections import Counter
from datetime import datetime
from math import isfinite
from pathlib import Path
import sys
from time import perf_counter
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
IMPL=HERE.parent
B=IMPL/"B"
PROTOCOL=IMPL/"A/protocol_20261124.json"
MODEL=B/"00_模型缓存/GroundingDINO_tiny_a2bb814"
B_CODE=B/"01_脚本/b_detector_20261124.py"
sys.path.insert(0,str(B_CODE.parent))
import b_detector_20261124 as bd

from importlib.util import module_from_spec,spec_from_file_location
spec=spec_from_file_location("c_metrics",HERE/"C_指标复算_20261124.py")
m=module_from_spec(spec)
spec.loader.exec_module(m)

def inputs():
    prep=IMPL/"A/prepare_03"
    a_manifest=prep/"A_D95_detector_manifest.jsonl"
    a_receipt=prep/"receipt.json"
    old=m.load_json(a_receipt)
    historical=m.load_json(HERE/"historical_D/baseline_receipt.json")
    root=Path(historical["image_root"])
    ind=HERE/"independent_controls_01"
    c_manifest=ind/"detector_manifest_blind.jsonl"
    c_receipt=ind/"receipt.json"
    external=m.load_json(c_receipt)
    bindings=((a_manifest,a_receipt,old["artifacts"][a_manifest.name],root,95,179),
        (c_manifest,c_receipt,external["outputs"][c_manifest.name],Path(external["image_root"]),32,56))
    protocol_hash=m.sha(PROTOCOL)
    if protocol_hash!=old["protocol_sha256"] or protocol_hash!=external["protocol_sha256"]:
        raise ValueError("A/C prep uses a different arm protocol")
    for manifest,receipt,digest,_,_,_ in bindings:
        if m.sha(manifest)!=digest:
            raise ValueError(f"Unbound B input: {manifest}")
    return bindings

def prepare_batch(path, root, n, n_views):
    rows=list(m.index(m.load_jsonl(path)).values())
    counts=Counter()
    if len(rows)!=n:
        raise ValueError("Unexpected B member count")
    expected=0
    for row in rows:
        p=row["p"]
        width,height=row["width"],row["height"]
        whole=row["whole_crop"]
        ctx=row["context_crop"]
        if not isfinite(p) or not .55<=p<=1 or whole!=[0,0,width,height]:
            raise ValueError("Unexpected B queue score or whole crop")
        expected+=1
        if ctx is not None:
            l,t,r,b=ctx
            if whole==ctx or not (0<=l<r<=width and 0<=t<b<=height):
                raise ValueError("Invalid context crop")
            expected+=1
        image=(root/row["path"]).resolve()
        if not image.is_relative_to(root.resolve()) or m.sha(image)!=row["image_sha256"]:
            raise ValueError(f"Wrong B input pixels: {row['image_id']}")
    if expected!=n_views:
        raise ValueError(f"Unexpected view count: {expected} != {n_views}")
    return rows

def score(detector, out, manifest, pre_receipt, root, n, n_views, lock, list_path):
    start=perf_counter()
    rows=prepare_batch(manifest,root,n,n_views)
    path=out/"detections.jsonl"
    out.mkdir()
    detector.reset_peak()
    failures=[]
    counts=Counter()
    journal_seconds=0
    with path.open("x",encoding="utf-8",newline="\n") as handle:
        import json
        for i,a in enumerate(rows,1):
            image=bd.load_rgb(root/a["path"])
            w,h=image.size
            if (w,h)!=(a["width"],a["height"]):
                raise ValueError(f"Decode size mismatch on {a['image_id']}")
            views={"whole":a["whole_crop"]}
            if a["context_crop"] is not None:
                views["context"]=a["context_crop"]
            for view,crop in views.items():
                started=perf_counter()
                error=None
                detections=[]
                try:
                    raw=detector.detect(image.crop(crop))
                    for detection in raw:
                        x0,y0,x1,y1=detection["box"]
                        absolute=bd.clip_box([x0+crop[0],y0+crop[1],x1+crop[0],y1+crop[1]],w,h)
                        detections.append({"box":absolute,"score":detection["score"],"text_label":detection["text_label"]})
                    status="ok"
                except Exception as exc:
                    status="error"
                    error=f"{type(exc).__name__}: {exc}"
                    failures.append({"image_id":a["image_id"],"view":view,"error":error})
                    detections=[]
                elapsed=perf_counter()-started
                journal_seconds+=elapsed
                counts[(view,status)]+=1
                row={k:a[k] for k in ("image_id","image_sha256","p","path","highest_view_index")}
                row.update(view=view,crop=crop,status=status,detections=detections,seconds=elapsed)
                if error is not None:
                    row["error"]=error
                handle.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
            handle.flush()
            if i%16==0 or i==len(rows):
                print(f"{out.name} {i}/{len(rows)} images, {len(failures)} failed views",flush=True)
    digest=m.sha(manifest)
    bound=m.load_json(lock)
    code={str(B_CODE):m.sha(B_CODE),str(Path(__file__)):m.sha(Path(__file__))}
    if digest!=bound["manifests"][str(manifest)] or code!=bound["code_sha256"]:
        raise ValueError("B input or code changed between lock and detection")
    m.dump(out/"receipt.json",{"protocol_sha256":m.sha(PROTOCOL),"input_manifest_sha256":digest,
        "input_manifest":str(manifest),"prepare_receipt_sha256":m.sha(pre_receipt),
        "output_sha256":m.sha(path),"detector_lock_sha256":m.sha(lock),"approval_sha256":m.sha(list_path),
        "rows":sum(counts.values()),"members":len(rows),"view_counts":{"/".join(k):v for k,v in counts.items()},
        "failures":failures,"detector_seconds":journal_seconds,"seconds":perf_counter()-start,
        "peak_reserved_mib":detector.peak_reserved_mib()})
    if failures or sum(counts.values())!=n_views:
        raise SystemExit("Detector failures or missing output views, preserving journal")

def main(out, approval):
    batches=inputs()
    approved=m.load_json(approval)
    if (approved["stage"]!="R0" or approved["approved"] is not True or
        approved["protocol_sha256"]!=m.sha(PROTOCOL) or
        approved["manifests"]!={str(b[0]):m.sha(b[0]) for b in batches}):
        raise ValueError("R0 approval does not bind both inference inputs")
    if m.sha(B_CODE)!="7fec8d5e39e20004407762b2d1ac35e338b32275d22596260119855ae273b7b4":
        raise ValueError("Detector code differs from successful B R0")
    binding=bd.binding(MODEL)
    if not binding["weight_check"]["match"]:
        raise ValueError("Grounding DINO frozen weight mismatch")
    smoke=m.load_json(B/"02_冒烟/B_冒烟回执_20261124.json")
    if smoke["detector_binding"]["files"]!=binding["files"] or smoke["failures"]:
        raise ValueError("Detector files differ from successful B R0")
    out.mkdir(parents=True)
    lock=out/"detector_lock.json"
    m.dump(lock,{"protocol_sha256":m.sha(PROTOCOL),"manifests":approved["manifests"],
        "code_sha256":{str(B_CODE):m.sha(B_CODE),str(Path(__file__)):m.sha(Path(__file__))},
        "locked_at":datetime.now().astimezone().isoformat(),"r0_approval_sha256":m.sha(approval),
        "binding":binding})
    detector=bd.Detector(MODEL)
    for name,batch in zip(("historical_D","independent"),batches):
        manifest, receipt, _, root, members, views = batch
        score(detector,out/name,manifest,receipt,root,members,views,lock,approval)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("approval",type=Path)
    args=parser.parse_args()
    main(args.out,args.approval)

