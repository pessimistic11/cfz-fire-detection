"""Build a fixed unlabeled replay set from the previous official test ZIP."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
from zipfile import ZipFile

from PIL import Image, ImageOps


WORK = Path(__file__).resolve().parent
ROOT = WORK / "提交材料_20261118"
SELFTEST = ROOT / "04-自测数据与结果"
SALT = 20261118


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-test-zip", type=Path, required=True)
    args = parser.parse_args()
    lock_path = WORK / "决赛技术基线锁定_20261118.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for relative, digest in lock["frozen_files_sha256"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"基线文件已变更：{relative}")

    output_path = SELFTEST / "images"
    if output_path.exists():
        raise FileExistsError(output_path)
    selected = []
    source_digests = set()
    with ZipFile(args.previous_test_zip) as archive:
        names = sorted({item.filename for item in archive.infolist() if not item.is_dir()
                        and PurePosixPath(item.filename).suffix.lower() in {".jpg", ".jpeg"}})
        if len(names) != 5313:
            raise ValueError(f"预赛原始图像 ZIP 应有 5313 张 JPEG，实际 {len(names)}")
        random.Random(SALT).shuffle(names)
        for name in names:
            data = archive.read(name)
            digest = hashlib.sha256(data).hexdigest()
            if digest in source_digests:
                continue
            with Image.open(io.BytesIO(data), formats=["JPEG"]) as image:
                image.load()
                if len(selected) < 20:
                    encoded = io.BytesIO()
                    ImageOps.exif_transpose(image).convert("RGB").save(encoded, format="PNG")
                    payload, extension = encoded.getvalue(), ".png"
                else:
                    payload, extension = data, ".jpg"
            source_digests.add(digest)
            selected.append((name, digest, payload, extension))
            if len(selected) == 200:
                break

    if len(selected) != 200:
        raise RuntimeError("无法构成 200 张不同源文件")
    output_path.mkdir()
    records = []
    for index, (name, digest, payload, extension) in enumerate(selected, 1):
        filename = f"case_{index:03}{extension}"
        p = output_path / filename
        with p.open("xb") as handle:
            handle.write(payload)
        records.append({"path": filename, "sha256": sha(p), "bytes": len(payload),
                        "source_member": name, "source_sha256": digest,
                        "encoding": "EXIF-normalized RGB PNG" if extension == ".png" else "Original JPEG bytes"})
    manifest = {
        "count": len(records), "sampling_seed": SALT, "source": "组委会提供的预赛测试图片",
        "scope": "仅供组委会决赛 200 图复现核对，附件 2 第一节允许复用已有测试图片",
        "used_for_selection_or_training": False,
        "frozen_baseline_sha256": sha(lock_path), "images": records,
    }
    with (SELFTEST / "自测图片清单_20261118.json").open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({"jpg": 180, "png": 20, "images": len(records),
                      "bytes": sum(row["bytes"] for row in records)}))


if __name__ == "__main__":
    main()
