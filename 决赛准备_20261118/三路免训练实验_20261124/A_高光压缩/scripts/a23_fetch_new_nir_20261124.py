"""A23: fetch two extra NIRPed capture nights as independent light-source material.

The 49-image external set already used eight NIRPed dates; these two nights
(2020-06-24, 2021-03-10) are unused, so they are new independent light scenes.
Each file is verified against the git blob SHA recorded in the repository tree,
exactly as C did for the original set.
"""
import hashlib
import json
import urllib.request
from pathlib import Path

SOURCES = Path("F:/AI/决赛准备_20261118/光源定位复判实施_20261124/C/work/sources")
TREE = SOURCES / "nir_tree.json"
DEST = Path("F:/AI/决赛准备_20261118/三路免训练实验_20261124/A_高光压缩/new_source/nir")
COMMIT = "5531eb05a204537236483aae3c91772208f4b4d1"
RAW = f"https://raw.githubusercontent.com/XiaobiaoDai/NIRPed/{COMMIT}/"

DATES = ("20200624", "20210310", "20200607")
PER_DATE = 3


def blob_sha(content):
    header = f"blob {len(content)}\0".encode()
    return hashlib.sha1(header + content).hexdigest()


def sha256_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    tree = json.loads(TREE.read_text(encoding="utf-8"))
    entries = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("path", "").lower().endswith(".png"):
                entries.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(tree)
    DEST.mkdir(parents=True, exist_ok=True)
    receipt = []
    for date in DATES:
        picked = [item for item in entries if date in item["path"]][:PER_DATE]
        if len(picked) < PER_DATE:
            raise SystemExit(f"not enough entries for {date}")
        for item in picked:
            name = item["path"].split("/")[-1]
            url = RAW + urllib.parse.quote(item["path"])
            with urllib.request.urlopen(url, timeout=60) as response:
                content = response.read()
            actual = blob_sha(content)
            if actual != item["sha"]:
                raise SystemExit(f"blob sha mismatch {name}: {actual} != {item['sha']}")
            if len(content) != item["size"]:
                raise SystemExit(f"size mismatch {name}")
            target = DEST / name
            existing = DEST / name
            if existing.exists() and sha256_file(existing) == hashlib.sha256(content).hexdigest():
                print(f"  {date} {name} already present", flush=True)
                continue
            target.write_bytes(content)
            receipt.append({"date": date, "file": name, "bytes": len(content),
                            "git_blob": actual, "sha256": hashlib.sha256(content).hexdigest(),
                            "path": item["path"]})
            print(f"  {date} {name} {len(content)} bytes ok", flush=True)
    (DEST / "fetch_receipt.json").write_text(
        json.dumps({"source": RAW, "commit": COMMIT, "files": receipt},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"downloaded": len(receipt), "dates": list(DATES)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
