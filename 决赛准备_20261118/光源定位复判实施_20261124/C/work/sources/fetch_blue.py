from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from io import RawIOBase
from pathlib import Path
import csv
import json
import zipfile
import requests

here = Path(__file__).resolve().parent
dest = here/"blue"
dest.mkdir(exist_ok=True)
size = 399168797
chunk_size = 1048576
url = "https://zenodo.org/api/records/22932202/files/BlueFlame-RGBT_IR8.zip/content"
full = here/"BlueFlame-RGBT_IR8.zip"

@lru_cache(maxsize=48)
def block(index):
    p = here/"blue_ranges"/f"{index:04d}.part"
    lo, hi = index*chunk_size, min((index+1)*chunk_size,size)-1
    if p.is_file() and p.stat().st_size == hi-lo+1:
        return p.read_bytes()
    r = requests.get(url, headers={"Range":f"bytes={lo}-{hi}"}, params={"range_start":lo}, timeout=(12,25))
    r.raise_for_status()
    if r.headers.get("Content-Range") != f"bytes {lo}-{hi}/{size}" or len(r.content) != hi-lo+1:
        raise ValueError(f"Unexpected range {r.headers.get('Content-Range')}")
    p.parent.mkdir(exist_ok=True)
    p.write_bytes(r.content)
    return r.content

class Remote(RawIOBase):
    def __init__(self):
        self.pos = 0
    def seekable(self):
        return True
    def readable(self):
        return True
    def tell(self):
        return self.pos
    def seek(self, offset, whence=0):
        base = (0, self.pos, size)[whence]
        if base+offset < 0:
            raise ValueError("negative seek")
        self.pos = base+offset
        return self.pos
    def read(self,n=-1):
        stop = size if n < 0 else min(size,self.pos+n)
        pieces = []
        while self.pos < stop:
            index, offset = divmod(self.pos,chunk_size)
            data = block(index)
            length = min(stop-self.pos,len(data)-offset)
            pieces.append(data[offset:offset+length])
            self.pos += length
        return b"".join(pieces)

with zipfile.ZipFile(here/"metadata.zip") as z:
    metadata = list(csv.DictReader(z.read("metadata/master_manifest.csv").decode("utf-8-sig").splitlines()))
    confounders = list(csv.DictReader(z.read("metadata/thermal_confounder_annotations.csv").decode("utf-8-sig").splitlines()))
    print("confounders",list(confounders[0]),flush=True)

groups = {}
for row in metadata:
    if row["ir8_exists"] != "True" or row["ir16_usable"] != "True":
        continue
    groups.setdefault(row["source_session"],[]).append(row)
sample=[]
for group, rows in sorted(groups.items()):
    print(group,len(rows),len({r["leakage_component_id"] for r in rows}),flush=True)
    n = 14 if "present" in group else 7
    for ref in (rows[(i+1)*len(rows)//(n+1)] for i in range(n)):
        sample.append(ref)

def fetch(row):
    name=row["ir8_file"]
    path=dest/Path(name).name
    try:
        with zipfile.ZipFile(full if full.exists() else Remote()) as z:
            image=z.read(name)
        path.write_bytes(image)
        return {**row,"local_file":path.name,"sha256":sha256(image).hexdigest()}
    except Exception as e:
        print(name,repr(e),flush=True)
        return {**row,"error":str(e)}
with ThreadPoolExecutor(max_workers=8) as ex:
    results=list(ex.map(fetch,sample))
(dest/"sources.json").write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
print("downloaded",sum("sha256" in x for x in results),flush=True)

