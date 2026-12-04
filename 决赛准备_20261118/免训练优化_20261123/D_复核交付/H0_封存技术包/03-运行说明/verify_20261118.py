"""Read-only integrity and prediction-format checks for the finals package."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "04-自测数据与结果"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("JSON 包含重复键")
    return result


def main():
    manifest = ROOT / "03-运行说明/SHA256SUMS_20261118.txt"
    listed = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = (ROOT / relative).resolve(strict=True)
        if not path.is_relative_to(ROOT) or relative in listed or sha(path) != expected:
            raise ValueError(f"SHA-256 校验失败：{relative}")
        listed.add(relative)

    images = json.loads((DATA / "自测图片清单_20261118.json").read_text(encoding="utf-8"), object_pairs_hook=unique)
    names = [row["path"] for row in images["images"]]
    if images["count"] != 200 or len({name.casefold() for name in names}) != 200:
        raise ValueError("自测图片清单数量或重复项错误")
    if {p.name for p in (DATA / "images").iterdir()} != set(names):
        raise ValueError("自测图片目录与清单不一致")
    if {Path(name).suffix.lower() for name in names} != {".jpg", ".png"}:
        raise ValueError("自测图片须包含 JPG 和 PNG")
    for row in images["images"]:
        path = DATA / "images" / row["path"]
        if path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
            raise ValueError(f"自测图片不匹配：{row['path']}")

    collected = []
    for name in ("单图预测汇总_20261118.json", "整目录预测_20261118.json"):
        path = DATA / name
        document = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
        if set(document) != {"predictions"} or not isinstance(document["predictions"], dict):
            raise ValueError(f"自测 JSON 格式错误：{name}")
        labels = document["predictions"]
        if set(labels) != set(names) or any(type(label) is not int or label not in (0, 1) for label in labels.values()):
            raise ValueError(f"自测 JSON 成员或类型错误：{name}")
        collected.append(labels)
    if collected[0] != collected[1]:
        raise ValueError("自测 JSON 逐图不一致")
    print(json.dumps({"pass": True, "checksummed_files": len(listed), "matching_images": len(names),
                      "fire": sum(collected[0].values()), "safe": len(names) - sum(collected[0].values())}))


if __name__ == "__main__":
    main()
