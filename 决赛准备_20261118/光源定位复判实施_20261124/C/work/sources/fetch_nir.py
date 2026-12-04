from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256, sha1
from pathlib import Path
from urllib.parse import quote
import json
import requests

root = Path(__file__).resolve().parent
dest = root / "nir"
dest.mkdir(exist_ok=True)
data = json.loads((root/"nir_tree.json").read_bytes())
rev = data["sha"]
rows = defaultdict(list)
for item in data["tree"]:
    path = item["path"]
    if "/miniNIRPed/" in path and path.endswith(".png"):
        file = path.split("/")[-1]
        rows[(path.split("/")[-2],file[4:14])].append(item)
print([(k,len(v)) for k,v in rows.items()],flush=True)
sample = []
for split in ("test","val","train"):
    groups = sorted((k,v) for k,v in rows.items() if k[0] == split)
    for _, values in groups:
        if len(values) < 5:
            sample.extend(values)
        else:
            sample.extend(values[i*(len(values)-1)//4] for i in range(5))

def fetch(item):
    path = item["path"]
    file = path.split("/")[-1]
    u = f"https://raw.githubusercontent.com/XiaobiaoDai/NIRPed/{rev}/{quote(path)}"
    try:
        r = requests.get(u,timeout=20)
        r.raise_for_status()
        raw = r.content
        h = sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if h != item["sha"] or len(raw) != item["size"]:
            raise ValueError("Git blob mismatches source")
        (dest/file).write_bytes(raw)
        return dict(file=file,source_path=path,source_url=u,sha256=sha256(raw).hexdigest(),git_blob=h)
    except Exception as e:
        return dict(file=file,error=str(e))

with ThreadPoolExecutor(10) as pool:
    results=list(pool.map(fetch, sample[:65]))
(dest/"sources.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
print(f"downloaded {sum('error' not in row for row in results)}/{len(results)}",flush=True)

