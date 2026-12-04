import json
import os
from huggingface_hub import hf_hub_download

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

for fname in ["data/openfire_train.json", "data/openfire_val.json"]:
    p = hf_hub_download(repo_id="pyronear/openfire", repo_type="dataset", filename=fname)
    d = json.load(open(p, "r", encoding="utf-8"))
    print(f"=== {fname} ===")
    print(f"top-level type: {type(d).__name__}")
    if isinstance(d, dict):
        print(f"keys: {list(d.keys())}")
        for k, v in d.items():
            vlen = len(v) if hasattr(v, "__len__") else "-"
            print(f"  {k}: type={type(v).__name__} len={vlen}")
            if isinstance(v, list) and v:
                print(f"    first item: {v[0]!r}"[:400])
            elif isinstance(v, dict) and v:
                first_key = next(iter(v.keys()))
                print(f"    first key={first_key!r} val={v[first_key]!r}"[:400])
    elif isinstance(d, list):
        print(f"len: {len(d)}")
        if d:
            print(f"first: {d[0]!r}"[:400])