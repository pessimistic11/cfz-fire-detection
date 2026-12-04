from collections import defaultdict
from io import BytesIO
from pathlib import Path
import json
import re
import zipfile
import numpy as np
from PIL import Image, ImageOps, ImageDraw

WORK=Path(__file__).resolve().parent
S=WORK/"sources"
def make_sheet(prefix, records):
    for start in range(0,len(records),20):
        group=records[start:start+20]
        page=Image.new("RGB",(1320,230*((len(group)+3)//4)), "#202124")
        draw=ImageDraw.Draw(page)
        for i,(name,data,extra) in enumerate(group):
            x,y=i%4*330,i//4*230
            with Image.open(BytesIO(data)) as src:
                im=ImageOps.exif_transpose(src).convert("RGB")
            arr=np.asarray(im)
            g=float(((arr.max(2)-arr.min(2))<=8).mean())
            im.thumbnail((316,195))
            page.paste(im,(x+5,y))
            draw.text((x+5,y+195),name,fill="white")
            draw.text((x+5,y+211),f"{extra} gray={g:.3f}",fill="#bacee0")
        page.save(WORK/f"review_{prefix}_{start//20+1}.jpg",quality=91)
    print(prefix,len(records))

def flame():
    result=[]
    with zipfile.ZipFile(S/"FLAME-T.zip") as z:
        names=set(z.namelist())
        groups=defaultdict(list)
        for path in sorted(names):
            hit=re.fullmatch(r"FLAME-T/(Point [A-F])/images/(.*)\.(?:jpeg|jpg|png)",path,re.I)
            if not hit:
                continue
            point,stem=hit.groups()
            label=f"FLAME-T/{point}/labels/{stem}.txt"
            if label not in names:
                continue
            rows = [r.split() for r in z.read(label).decode().splitlines() if r.strip()]
            if not rows:
                continue
            camera=re.split(r"_|\s|\d{3,}",stem,maxsplit=1)[0]
            area=max(float(r[3])*float(r[4]) for r in rows)
            groups[(point,camera)].append((path,area))
        for (point,camera),group in sorted(groups.items()):
            group=sorted(group,key=lambda a:a[1])
            for idx in sorted(set(int((len(group)-1)*fraction) for fraction in (.1,.4,.75,.95))):
                path,area=group[idx]
                result.append((point[-1]+"/"+Path(path).name,z.read(path),f"annotated {area:.2%}"))
                dest=WORK/"flame"
                dest.mkdir(exist_ok=True)
                (dest/(point[-1]+"_"+Path(path).name)).write_bytes(z.read(path))
    make_sheet("flame",result)

def nir():
    rows=json.loads((S/"nir/sources.json").read_bytes())
    result=[]
    for row in rows:
        if "error" in row:
            continue
        data=(S/"nir"/row["file"]).read_bytes()
        raw=np.asarray(Image.open(BytesIO(data)).convert("L"))
        if (raw>=200).sum() < 4:
            continue
        result.append((row["file"],data,f"Y>=200: {int((raw>=200).sum())}"))
    make_sheet("nir",result)

def blue():
    rows=json.loads((S/"blue/sources.json").read_bytes())
    result=[]
    for row in rows:
        if "error" not in row:
            result.append((row["capture_id"],(S/"blue"/row["local_file"]).read_bytes(),"thermal "+row["split"]))
    make_sheet("blue",result)

if __name__=="__main__":
    import sys
    for name in sys.argv[1:]:
        globals()[name]()

