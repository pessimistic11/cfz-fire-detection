"""Verify and summarize A/B results against C's frozen, separately stored labels."""
import argparse
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from time import perf_counter
import sys

from PIL import Image, ImageDraw, ImageOps

HERE=Path(__file__).resolve().parent
A=HERE.parent/"A"
sys.path.insert(0,str(A))
from light_recheck import decide

spec=spec_from_file_location("c_metrics", HERE/"C_指标复算_20261124.py")
m=module_from_spec(spec)
spec.loader.exec_module(m)

def verify(path,digest):
    if m.sha(path)!=digest:
        raise ValueError(f"Receipt mismatch: {path}")
    return path

def historical(source,candidate,receipt):
    record=m.load_json(receipt)
    if record["stage"]!="evaluate" or record["protocol_sha256"]!=m.sha(m.PROTOCOL):
        raise ValueError("A evaluation receipt binds a different protocol")
    verify(candidate,record["artifacts"][candidate.name])
    base=m.load_json(source/"baseline_receipt.json")
    for name,digest in base["outputs"].items():
        verify(source/name,digest)
    return m.load_jsonl(candidate), source/"controls.jsonl", Path(base["image_root"]), base["inputs"]

def independent(source,prep,detector,receipt,detector_lock):
    record=m.load_json(prep/"receipt.json")
    pre_files={name:verify(prep/name,digest) for name,digest in record["outputs"].items()}
    lock=m.load_json(source/"lock_receipt.json")
    for name,digest in lock["annotations_and_audits"].items():
        verify(source/name,digest)
    protocol=m.sha(m.PROTOCOL)
    if (protocol!=record["protocol_sha256"] or protocol!=lock["frozen_protocol_sha256"] or
            record["input_manifest_sha256"]!=m.sha(source/"manifest_blind.jsonl") or
            record["inputs"][str(A/"light_recheck.py")]!=m.sha(A/"light_recheck.py")):
        raise ValueError("Independent preparation SHA binding mismatch")
    b=m.load_json(receipt)
    if (b["protocol_sha256"]!=protocol or
            b["input_manifest_sha256"]!=m.sha(pre_files["detector_manifest_blind.jsonl"])):
        raise ValueError("B receipt uses the wrong independent manifest or protocol")
    lock_hash=b["detector_lock_sha256"]
    if len(lock_hash)!=64 or any(c not in "0123456789abcdef" for c in lock_hash):
        raise ValueError("B receipt missing pre-run model/processor/code binding")
    verify(detector,b["output_sha256"])
    verify(detector_lock,lock_hash)
    model_lock=m.load_json(detector_lock)
    if (model_lock["protocol_sha256"]!=protocol or
            model_lock["manifests"].get(b["input_manifest"])!=b["input_manifest_sha256"]):
        raise ValueError("B model lock uses the wrong independent manifest or protocol")
    evidence=m.index(m.load_jsonl(pre_files["evidence.jsonl"]))
    b_rows=defaultdict(list)
    seen=set()
    for row in m.load_jsonl(detector):
        k=(row["image_id"],row["image_sha256"])
        if k not in evidence or (k,row["view"]) in seen:
            raise ValueError(f"Wrong or duplicate detector identity: {k}")
        seen.add((k,row["view"]))
        b_rows[k].append(row)
    rows=[{**base,**decide(base,b_rows[key])} for key,base in evidence.items()]
    return rows,pre_files["controls.jsonl"], source, {
        str(path):m.sha(path) for path in [prep/"receipt.json",receipt,detector,detector_lock,*pre_files.values()]}

def draw_overlay(path,original,result):
    with Image.open(original,formats=["JPEG","PNG"]) as f:
        im=ImageOps.exif_transpose(f).convert("RGB")
    scale=min(1,1100/max(im.size))
    im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS)
    info=150
    canvas=Image.new("RGB",(max(800,im.width),im.height+info),"#141922")
    canvas.paste(im,(0,0))
    draw=ImageDraw.Draw(canvas)
    def box(bounds,color):
        l,t,r,b=bounds
        draw.rectangle((round(l*scale),round(t*scale),max(0,round(r*scale)-1),max(0,round(b*scale)-1)),outline=color,width=2)
    box(result["highest_view_box"],"#69bfff")
    for component in (result.get("bright") or {}).get("components",[]):
        for y,x,end in component["rle"]:
            draw.line((x*scale,y*scale,max(x,end-1)*scale,y*scale),fill="#ffee42",width=1)
        xc,yc=component["centroid"]
        xx,yy=xc*scale,yc*scale
        draw.ellipse((xx-2,yy-2,xx+2,yy+2),fill="#ffee42")
    tags=[]
    for det in result.get("detections",[]):
        if det["kind"] not in ("light","flame"):
            continue
        color="#58e899" if det["kind"]=="light" else "#ff8c79"
        box(det["box"],color)
        x,y=det["box"][:2]
        x,y=x*scale,y*scale
        while any(abs(x-a)<125 and abs(y-b)<12 for a,b in tags):
            y+=12
        tags.append((x,y))
        draw.text((x,y),f'{det["view"]} {det["normalized_text_label"]} {det["score"]:.3f}',fill=color,
                  stroke_width=2,stroke_fill="black")
    y=im.height+8
    draw.text((10,y),"BLUE  V_official top-response crop     YELLOW  actual bright mask",fill="#b6d3f5")
    draw.text((10,y+18),"GREEN  qualified light box     SALMON  flame phrase box",fill="#b6d3f5")
    draw.text((10,y+36),f'{result["image_id"]}  truth={result["fire_label"]}  visual={result["visual"]}  HSV={result["hsv"]}  candidate={result["prediction"]}  p={result["p"]:.5f}',fill="white")
    for i,reason in enumerate(result["reasons"][:3]):
        draw.text((10,y+54+i*16),reason,fill="white")
    match_rates=[p["coverage"] for match in result.get("matches",[]) for p in match["light_pairs"] if p["matched"]]
    if match_rates:
        draw.text((10,y+104),"Matched pixel coverage: "+", ".join(f"{x:.1%}" for x in match_rates),fill="white")
    canvas.save(path)

def report(source,loaded,out):
    started=perf_counter()
    result_rows,control_path,root,bindings=loaded
    manifest_path=source/"manifest_blind.jsonl"
    labels_path=source/"private_labels/labels.jsonl"
    manifest=m.index(m.load_jsonl(manifest_path))
    labels=m.index(m.load_jsonl(labels_path))
    controls=m.index(m.load_jsonl(control_path))
    decisions=m.index(result_rows)
    for name,rows in (("labels",labels),("controls",controls),("candidate",decisions)):
        m.compare_members(manifest,rows,name)
    attribution_path=source/"private_labels/light_attribution_review.jsonl"
    if attribution_path.is_file():
        findings=m.index(m.load_jsonl(attribution_path))
        if not findings.keys() <= labels.keys():
            raise ValueError("Attribution review contains an unknown row")
        bindings[str(attribution_path)]=m.sha(attribution_path)
        for key,review in findings.items():
            if labels[key]["fire_label"]!=0 or review["label_reopened"]:
                raise ValueError("Attribution-only review must preserve the human binary labels")
            labels[key]={**labels[key],**{name:review[name] for name in
                ("light_attribution","attribution_certainty","review_note")}}
    paired,flips,examples,full=[],[],[],[]
    groups=defaultdict(list)
    no_flame_upper_bound=[]
    for k,a in sorted(manifest.items()):
        label,old,new=labels[k],controls[k],decisions[k]
        for f,g in [("p","p"),("visual","baseline_visual"),("hsv","baseline_visual_hsv"),
                    ("boxes","boxes"),("logits","logits"),("highest_view_index","highest_view_index")]:
            if old[f]!=new[g]:
                raise ValueError(f"Unmatched A/C baseline on {k}: {f}")
        if (new["width"],new["height"],new["path"])!=(a["width"],a["height"],a["path"]):
            raise ValueError(f"Candidate image geometry mismatch: {k}")
        pred=new["prediction"]
        if type(pred) is not int or pred not in (0,1) or pred>old["visual"]:
            raise ValueError(f"Candidate violates threshold rule: {k}")
        row={**old,"candidate":pred,"reasons":new["reasons"]}
        paired.append((label,row))
        bright=new.get("bright")
        if (old["visual"] and bright and not bright["insufficient_reasons"] and
                not new["unmatched_component_labels"] and not new["protected_view_indices"]):
            if label["fire_label"]==0:
                no_flame_upper_bound.append(a["image_id"])
        for field in ("source_group","dataset","color_group","natural_bw_or_ir",
                      "light_attribution","attribution_certainty","fire_with_light","fire_with_heater","overexposed_flame_visual"):
            groups[f"{field}={label.get(field)}"].append((label,row))
        entry={**new,"fire_label":label["fire_label"],"small_fire_label":label["small_fire_label"],
               "light_attribution":label.get("light_attribution"),"visual_review_note":label.get("review_note"),
               "attribution_certainty":label.get("attribution_certainty"),
               "visual":old["visual"],"hsv":old["hsv"]}
        full.append({f:entry[f] for f in ("image_id","image_sha256","p","fire_label","small_fire_label",
            "visual","hsv","prediction","reasons","light_attribution","attribution_certainty")})
        if pred!=old["visual"] or pred!=old["hsv"] or (label["fire_label"] is not None and pred!=label["fire_label"]):
            flips.append(entry)
        elif any(label.get(k) for k in ("fire_with_light","fire_with_heater","overexposed_flame_visual")):
            examples.append(entry)
    old_blocked=[r for a,r in paired if a["fire_label"]==0 and r["visual"]==1 and r["hsv"]==0]
    old_remaining=[r for a,r in paired if a["fire_label"]==0 and r["hsv"]==1]
    new_misses=[a["image_id"] for a,r in paired if a["fire_label"]==r["hsv"]==1 and r["candidate"]==0]
    small_misses=[a["image_id"] for a,r in paired if a["small_fire_label"]==a["fire_label"]==r["hsv"]==1 and r["candidate"]==0]
    new_misses_visual=[a["image_id"] for a,r in paired if a["fire_label"]==r["visual"]==1 and r["candidate"]==0]
    low_fire=[a["image_id"] for a,r in paired if a["fire_label"]==1 and r["visual"]==0]
    options=("visual","hsv","candidate")
    scores={pred:m.metrics(paired,pred) for pred in options}
    out.mkdir(parents=True)
    overlays=out/"overlays"
    overlays.mkdir()
    for entry in flips+examples:
        raw=root/entry["path"]
        verify(raw,entry["image_sha256"])
        draw_overlay(overlays/(entry["image_id"]+".png"),raw,entry)
    m.dump_rows(out/"flips_and_errors.jsonl",flips)
    m.dump_rows(out/"paired_predictions.jsonl",full)
    m.dump_rows(out/"candidate_unlabeled.jsonl",result_rows)
    m.dump(out/"evaluation.json",{
        "metrics":scores,
        "breakdown":{key:{pred:m.metrics(rows,pred) for pred in options} for key,rows in sorted(groups.items())},
        "old_blocked_fp_total":len(old_blocked),
        "old_blocked_fp_still_suppressed":[r["image_id"] for r in old_blocked if not r["candidate"]],
        "old_blocked_fp_p_ge_0_99":[{"image_id":r["image_id"],"candidate":r["candidate"],"reasons":r["reasons"]} for r in old_blocked if r["p"]>=.99],
        "old_remaining_fp_total":len(old_remaining),
        "old_remaining_fp_now_suppressed":[r["image_id"] for r in old_remaining if not r["candidate"]],
        "additional_true_fire_missed_vs_hsv":new_misses,"additional_small_fire_missed_vs_hsv":small_misses,
        "additional_true_fire_missed_vs_visual":new_misses_visual,
        "frozen_detection_fp_eligible_ignoring_flame_only":no_flame_upper_bound,
        "below_visual_threshold_fire":low_fire,"overlays":len(flips)+len(examples),
        "control_example_overlays":[r["image_id"] for r in examples]})
    paths=(manifest_path,labels_path,control_path,Path(__file__),Path(m.__file__),A/"light_recheck.py",m.PROTOCOL)
    m.dump(out/"receipt.json",{"inputs":{**bindings,**{str(p):m.sha(p) for p in paths}},
        "outputs":{p.relative_to(out).as_posix():m.sha(p) for p in sorted(out.rglob("*")) if p.is_file()},
        "seconds":perf_counter()-started})
    print(f"{len(paired)} members, {len(flips)+len(examples)} overlays")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    for mode in ("historical","independent"):
        sp=sub.add_parser(mode)
        sp.add_argument("source",type=Path)
        if mode=="independent":
            sp.add_argument("prep",type=Path)
            sp.add_argument("--detector-lock",type=Path,required=True)
        sp.add_argument("result",type=Path)
        sp.add_argument("receipt",type=Path)
        sp.add_argument("out",type=Path)
    a=p.parse_args()
    if a.mode=="historical":
        loaded=historical(a.source,a.result,a.receipt)
        loaded[-1].update({str(x):m.sha(x) for x in (a.result,a.receipt)})
    else:
        loaded=independent(a.source,a.prep,a.result,a.receipt,a.detector_lock)
    report(a.source,loaded,a.out)

