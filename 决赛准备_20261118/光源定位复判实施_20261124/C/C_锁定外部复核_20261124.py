"""Freeze C's external image group, blind manifest, labels and evidence hashes."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
import argparse
import csv
import json
import re
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE/"work"
S = WORK/"sources"
TRAIN = ROOT.parent/"比赛项目归档_20261017/01_最终模型与复现_20261017/data/official1100"
STUDY = ROOT.parent/"离线火情规则研究_1200张_20261123/标注样本清单_1200张_20261123.json"
SELF = ROOT/"打榜最高版候选_20261124/提交材料_20261118/04-自测数据与结果/自测图片清单_20261118.json"
PROTOCOL=HERE.parent/"A/protocol_20261124.json"

FLAME = {
    "A_Tau_62.jpeg": "暗坡面可见细长明亮火头",
    "B_Tau_243.jpeg": "坡面远处孤立亮火头，与作者火框相符",
    "C_Tau_292.jpeg": "远处点状高温火头，与作者火框相符",
    "D_Tau_485.jpeg": "暗坡面小火呈上卷轮廓",
    "F_Tau_741.jpeg": "坡面角落独立小火，与作者火框相符",
}
BLUE = {
    "BF_FP01__blue_flame_000271": (1,"thermal_flame","弯曲明亮焰体连于喷口"),
    "BF_FP01__blue_flame_000813": (1,"thermal_flame","喷口外小火和上卷热羽"),
    "BF_FP01__blue_flame_001897": (1,"thermal_flame","水平焰体及周围热羽"),
    "BF_FP01__blue_flame_003253": (1,"thermal_flame","斜向焰体"),
    "BF_FP01__blue_flame_003524": (1,"thermal_flame","倾斜喷焰轮廓清楚"),
    "BF_FP02__blue_flame_2__000024": (1,"flame_and_heater","横向燃气火焰与单独的电热器同框"),
    "BF_FP02__blue_flame_2__000125": (1,"flame_and_heater","偏下火焰与后方电热器同框"),
    "BF_FP03__blue_flame_4_000065": (1,"thermal_flame","明亮左向喷焰"),
    "BF_FP03__blue_flame_4_000086": (1,"flame_and_hot_object_unclear","焰体与另一高温部件同框，部件归因未确认"),
    "BF_FP03__blue_flame_4_000129": (1,"thermal_flame","上行喷焰，部分出框"),
    "BF_FP03__blue_flame_4_000301": (1,"thermal_flame","向右上弯折的焰体"),
    "BF_FA01__negativ_blue_flame_001256": (0,"electric_heater","电热丝呈稳定规则线圈状，采集标签无火"),
    "BF_FA01__negativ_blue_flame_001758": (0,"hot_torch_no_flame","热喷嘴亮，无外伸焰体"),
    "BF_FA02__neg_roomlight_000047": (0,"thermal_hot_object","热亮斑及热灯形物体，IR8 单帧无法确认可见光形态"),
}
NIR = {
    "Data20180702193728_161425N850F12.png": ("streetlamp_and_wet_road","亮点由路灯及湿路反射组成"),
    "Data20180702200327_665442N850F12.png": ("vehicle_headlight","前景及远处车辆灯光，无可见火焰"),
    "Data20180710194915_490661N850F12.png": ("headlights_and_streetlamp","左边车灯、右边路灯及拉长反光"),
    "Data20190325203558_928151.png": ("vehicle_headlight","左侧车灯及车辆亮反光"),
    "Data20190325204003_255358.png": ("wall_reflection","围墙及门边光斑，无火焰结构"),
    "Data20190326192010_940175.png": ("road_illumination","车辆前方路面呈宽亮斑"),
    "Data20190503193854_029823.png": ("distant_streetlights","多处远点灯光和道路亮物"),
    "Data20190503201154_833770.png": ("streetlamp","路灯与行人同框，无火焰结构"),
    "Data20190508195806_194398.png": ("vehicle_light","踏板车发光点与车体对齐"),
    "Data20190508200024_820877.png": ("headlight_lens_flare","来车灯高亮，角落还有光学耀斑"),
    "Data20190508210719_166137.png": ("streetlamp_lens_flare","路灯高亮及下方耀斑"),
    "Data20200521192837_735530N850F12.png": ("wet_road_reflection","路灯在湿斑形成狭长反射"),
    "Data20200525214342_514130N850F12.png": ("headlight_and_reflection","迎面车灯与湿路反射"),
    "Data20200525214550_520197N850F12.png": ("colored_lights_and_reflection","道路有多车灯，有可见色彩残余"),
    "Data20200528213202_598737N850F12.png": ("headlights_and_bright_sign","车辆灯组与上方饱和亮牌"),
    "Data20200529204814_687382N850F12.png": ("vehicle_headlight","路边迎面车灯，局部亮斑与车辆对应"),
    "Data20200529211716_800606N850F12.png": ("headlight_and_streetlamp","车灯、路灯和两处泛光同框"),
}

def digest(raw):
    return sha256(raw).hexdigest()

def file_sha(path):
    with path.open("rb") as stream:
        return __import__("hashlib").file_digest(stream,"sha256").hexdigest()

def json_file(path):
    return json.loads(path.read_bytes())

def write_json(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in rows),encoding="utf-8")

def bits(mask):
    return int.from_bytes(np.packbits(mask.ravel()).tobytes(),"big")

def inspect(raw, measure_color=True):
    with Image.open(BytesIO(raw),formats=["PNG","JPEG"]) as f:
        im=ImageOps.exif_transpose(f).convert("RGB")
    x=np.asarray(im) if measure_color else None
    g=im.convert("L")
    resize=g.resize((9,8),Image.Resampling.LANCZOS)
    a=np.asarray(resize)
    dh=bits(a[:,1:]>a[:,:-1])
    c=cv2.dct(np.float32(g.resize((32,32),Image.Resampling.LANCZOS)))[:8,:8]
    ph=bits(c>np.median(c.ravel()[1:]))
    return im.size, dh, ph, float(((x.max(2)-x.min(2))<=8).mean()) if measure_color else None

def official_reference():
    f=TRAIN/"official1100_grouped_folds.csv"
    with f.open(encoding="utf-8-sig",newline="") as stream:
        rows=list(csv.DictReader(stream))
    if len(rows)!=1100 or len({r["file_name"] for r in rows})!=1100:
        raise ValueError("Official train reference membership mismatch")
    def get(r):
        raw=(TRAIN/"images"/r["file_name"]).read_bytes()
        if digest(raw)!=r["sha256"]:
            raise ValueError("Official train image hash mismatch")
        _,dh,ph,_=inspect(raw, measure_color=False)
        return (r["file_name"],dh,ph,r["sha256"])
    with ThreadPoolExecutor(5) as ex:
        return list(ex.map(get,rows))

def record(raw, ext, dataset, group, member, truth, small, attribution, note, evidence, **extra):
    return (raw,ext,{
        "dataset":dataset, "source_unit":group,"source_member":member,"fire_label":truth,
        "small_fire_label":small,"light_attribution":attribution,"review_note":note,
        "label_source":evidence,"weight_ratio":[1,1],"fire_with_light":False,
        "natural_bw_or_ir":dataset in {"BlueFlame-RGBT","FLAME-T","NIRPed"},
        "overexposed_flame_visual":False,**extra,
    })

def gather(fs_review):
    results=[]
    with zipfile.ZipFile(S/"FLAME-T.zip") as z:
        for file,note in FLAME.items():
            point,name=file.split("_",1)
            base=f"FLAME-T/Point {point}"
            path=f"{base}/images/{name}"
            label=f"{base}/labels/{Path(name).stem}.txt"
            boxes=[tuple(map(float,row.split()[1:])) for row in z.read(label).decode().splitlines() if row.strip()]
            max_area=max(box[2]*box[3] for box in boxes)
            results.append(record(z.read(path),".jpg","FLAME-T",f"Point {point}/Tau",path,1,int(max_area<.01),
                "prescribed_burn",note,"author_box_plus_visual_review",annotated_max_fire_area_fraction=max_area,
                source_label_member=label, recording_event="Gran Canaria same prescribed burn"))
    blue={r["capture_id"]:r for r in json_file(S/"blue/sources.json")}
    for image_id,(truth,light,note) in BLUE.items():
        b=blue[image_id]
        raw=(S/"blue"/b["local_file"]).read_bytes()
        if digest(raw)!=b["sha256"] or int(b["target"])!=truth:
            raise ValueError(f"BlueFlame identity mismatch {image_id}")
        results.append(record(raw,".png","BlueFlame-RGBT",b["source_session"],b["ir8_file"],truth,
            None if truth==1 else 0,light,note,"author_capture_label_plus_visual_review",
            author_component=b["leakage_component_id"],author_visual_group=b["visual_group_id"],
            publisher_split=b["split"],fire_with_heater=light=="flame_and_heater"))
    nir={r["file"]:r for r in json_file(S/"nir/sources.json")}
    for name,(light,note) in NIR.items():
        n=nir[name]
        raw=(S/"nir"/name).read_bytes()
        if digest(raw)!=n["sha256"]:
            raise ValueError("NIRPed source file hash mismatch")
        date=re.match(r"Data(\d{8})",name).group(1)
        results.append(record(raw,".png","NIRPed",date,n["source_path"],0,0,light,note,
            "visual_review_of_documented_road_recording",source_asset_url=n["source_url"],git_blob=n["git_blob"]))
    if fs_review:
        for review in json_file(fs_review):
            filename=review["file"]
            path=S/"firesense"/filename
            raw=path.read_bytes()
            group=filename.split("_")[0]
            expected_video=group+".avi"
            result=record(raw,".png","FIRESENSE",group,review["video_member"],review["fire_label"],review["small_fire_label"],
                review["light_attribution"],review["note"],"author_video_class_plus_frame_visual_review",
                source_video_sha256=file_sha(S/"firesense"/expected_video), frame_index=int(path.stem.split("_")[-1]),
                fire_with_light=review.get("fire_with_light",False),
                overexposed_flame_visual=review.get("overexposed_flame_visual",False))
            results.append(result)
    return results

def clusters(entries, dup_links):
    parents=list(range(len(entries)))
    def find(i):
        while i!=parents[i]:
            i=parents[i]
        return i
    def join(i,j):
        ri,rj=find(i),find(j)
        if ri!=rj:
            parents[max(ri,rj)]=min(ri,rj)
    for i,entry in enumerate(entries):
        a=entry["label"]
        for j in range(i):
            b=entries[j]["label"]
            if a["dataset"]!=b["dataset"]:
                continue
            same_unit=a["source_unit"]==b["source_unit"]
            same_event=a.get("recording_event") and a["recording_event"]==b.get("recording_event")
            same_component=a.get("author_component") and a["author_component"]==b.get("author_component")
            if same_unit or same_event or same_component:
                join(i,j)
    for i,j in dup_links:
        join(i,j)
    return [f"G{find(i)+1:03d}" for i in range(len(entries))]

def run(out,fs_review):
    start=perf_counter()
    assets=sorted(gather(fs_review),key=lambda x:digest(x[0]))
    train=official_reference()
    study_manifest=json_file(STUDY)["images"]
    self_check=json_file(SELF)["images"]
    if len(study_manifest)!=1200 or len(self_check)!=200:
        raise ValueError("Exclusion manifest item count mismatch")
    exact_ref={sha:("official_train",name) for name,_,_,sha in train}
    exact_ref.update({r["sha256"]:("historical_study",r["id"]) for r in study_manifest})
    for r in self_check:
        exact_ref.update({r[k]:("final_self_check",r["path"]) for k in ("sha256","source_sha256")})
    study=[(r["id"],int(r["dhash"],16)) for r in study_manifest]
    entries, links, findings=[],[],[]
    for raw,ext,label in assets:
        h=digest(raw)
        (width,height),dh,ph,gray=inspect(raw)
        blocked=[]
        if h in exact_ref:
            blocked.append({"match":"exact","target":exact_ref[h]})
        for name,t_dh,t_ph,_ in train:
            a,b=(dh^t_dh).bit_count(),(ph^t_ph).bit_count()
            if min(a,b)<=4:
                blocked.append({"match":"perceptual","target":["official_train",name],"dhash_distance":a,"phash_distance":b})
        for name,t_dh in study:
            distance=(t_dh^dh).bit_count()
            if distance<=4:
                blocked.append({"match":"perceptual","target":["historical_study",name],"dhash_distance":distance})
        if blocked:
            findings.append({"source_member":label["source_member"],"action":"excluded_reference_match","matches":blocked})
            continue
        i=len(entries)
        for j,e in enumerate(entries):
            a,b=(dh^e["dh"]).bit_count(),(ph^e["ph"]).bit_count()
            if h==e["sha"] or min(a,b)<=4:
                links.append((i,j))
                findings.append({"source_member":label["source_member"],"action":"joined_component",
                                 "matched_source_member":e["label"]["source_member"],"dhash_distance":a,"phash_distance":b})
        if any(h==e["sha"] for e in entries):
            raise ValueError("Exact duplicate inside planned independent set")
        entries.append(dict(raw=raw,ext=ext,sha=h,dh=dh,ph=ph,width=width,height=height,label={**label,"gray_fraction":gray}))
    groups=clusters(entries,links)
    out.mkdir(parents=True)
    (out/"private_labels").mkdir()
    (out/"images").mkdir()
    manifest=[]
    labels=[]
    for i,(group,e) in enumerate(zip(groups,entries),1):
        image_id=f"C{i:04d}"
        name=f"images/{image_id}{e['ext']}"
        (out/name).write_bytes(e["raw"])
        key={"image_id":image_id,"image_sha256":e["sha"],"source_group":group}
        manifest.append({**key,"path":name,"width":e["width"],"height":e["height"]})
        labels.append({**key,**e["label"],"dhash64":f"{e['dh']:016x}","phash64":f"{e['ph']:016x}"})
    write_jsonl(out/"manifest_blind.jsonl",manifest)
    write_jsonl(out/"private_labels/labels.jsonl",labels)
    write_json(out/"private_labels/duplicate_audit.json",{
        "exact_reference_counts":{"official_train":len(train),"historical_study":len(study_manifest),
                                  "final_self_check":len(self_check)},
        "perceptual_reference_counts":{"official_train":len(train),"historical_study":len(study)},
        "perceptual_reference_gaps":"Final 200 self-check has bytes and source SHA only. No self-check pixels opened. No non-public test files used.",
        "cutoff_hamming_distance":4,
        "entries_considered":len(assets),"entries_kept":len(entries),"findings":findings})
    write_json(out/"lock_receipt.json",{
        "stage":"labels_locked_before_candidate_predictions",
        "locked_at":datetime.now().astimezone().isoformat(),
        "frozen_protocol_sha256":file_sha(PROTOCOL),
        "source_licenses_file":str(HERE/"C_来源与许可_20261124.md"),
        "scope":"independent external research validation; report source strata",
        "eligible_for_official_package_review":"pending D/team scope decision",
        "total":len(labels),"binary_labels":dict(Counter(str(r["fire_label"]) for r in labels)),
        "by_dataset":dict(Counter(r["dataset"] for r in labels)),
        "acquisition_components":len(set(groups)),
        "true_ir_or_bw":sum(r["natural_bw_or_ir"] and r["fire_label"]==1 for r in labels),
        "true_small_fire":sum(r["small_fire_label"]==1 and r["fire_label"]==1 for r in labels),
        "visible_light_and_fire":sum(r["fire_with_light"] and r["fire_label"]==1 for r in labels),
        "fire_and_nonflame_heater":sum(r.get("fire_with_heater",False) for r in labels),
        "annotations_and_audits":{x.relative_to(out).as_posix():file_sha(x)
            for x in [out/"manifest_blind.jsonl",*sorted((out/"private_labels").iterdir())]},
        "inputs":{str(x):file_sha(x) for x in (Path(__file__),STUDY,SELF,TRAIN/"official1100_grouped_folds.csv",
            S/"metadata.zip",S/"FLAME-T.zip",S/"BlueFlame_LICENSE.txt",S/"blue/sources.json",S/"nir/sources.json",*([fs_review] if fs_review else []))},
        "seconds":round(perf_counter()-start,3),
    })
    print(f"{len(labels)} locked, {len(set(groups))} components, {len(findings)} duplicate audit findings")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--firesense-review",type=Path)
    a=p.parse_args()
    run(a.out,a.firesense_review)

