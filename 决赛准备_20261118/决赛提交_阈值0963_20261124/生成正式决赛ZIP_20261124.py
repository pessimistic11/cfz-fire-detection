"""Create the six-section official ZIP after receiving the signed team documents."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from pypdf import PdfReader


WORK = Path(__file__).resolve().parent
PACKAGE = WORK / "提交材料_20261118"
MANIFEST = "03-运行说明/SHA256SUMS_20261118.txt"
ARCHIVE_NAME = "算法挑战赛_CFZ_陈乐观_决赛材料.zip"
PERSONAL_DOCUMENTS = {
    "signed": "05-承诺书/全队签字承诺书.pdf",
    "team": "06-信息核对表/队伍信息核对表.pdf",
}


def checked_document(path, *, single_page):
    path = path.resolve(strict=True)
    if path.suffix.lower() != ".pdf" or any(word in path.name for word in ("待补全", "核对稿", "草稿")):
        raise ValueError(f"请提供正式填写件或签字扫描件：{path.name}")
    pdf = PdfReader(path)
    if pdf.is_encrypted or not len(pdf.pages) or (single_page and len(pdf.pages) != 1):
        raise ValueError(f"PDF 页数或可读性不合规：{path.name}")
    return path.read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signed", required=True, type=Path, help="本人签署的一页 PDF 扫描件")
    parser.add_argument("--team", required=True, type=Path, help="填全并核对过的队伍信息 PDF")
    args = parser.parse_args()
    result = json.loads(subprocess.check_output([sys.executable, "-B", str(PACKAGE / "03-运行说明/verify_20261118.py")],
                                                text=True, encoding="utf-8"))
    if result.get("pass") is not True or result["matching_images"] != 200:
        raise ValueError("技术验收尚未通过")
    for relative in PERSONAL_DOCUMENTS.values():
        if any((PACKAGE / relative.partition("/")[0]).iterdir()):
            raise ValueError("签字件和表单应由命令行明确提供")
    docs = {PERSONAL_DOCUMENTS["signed"]: checked_document(args.signed, single_page=True),
            PERSONAL_DOCUMENTS["team"]: checked_document(args.team, single_page=False)}
    checksum = (PACKAGE / MANIFEST).read_text(encoding="utf-8")
    listed = {rel: sha for sha, rel in (line.split("  ", 1) for line in checksum.splitlines())}
    files = {p.relative_to(PACKAGE).as_posix(): p for p in PACKAGE.rglob("*") if p.is_file()}
    if set(files) != set(listed) | {MANIFEST}:
        raise ValueError("当前技术目录存在未封存内容")
    for relative, payload in docs.items():
        digest = hashlib.sha256(payload).hexdigest()
        checksum += f"{digest}  {relative}\n"
        listed[relative] = digest
    output = WORK / ARCHIVE_NAME
    temporary = WORK / (ARCHIVE_NAME + ".building")
    if output.exists() or temporary.exists():
        raise FileExistsError("已存在同名正式包或中间包")
    with ZipFile(temporary, "x", compression=ZIP_DEFLATED, compresslevel=1) as zipped:
        for relative, path in sorted(files.items()):
            if relative == MANIFEST:
                continue
            compression = ZIP_STORED if path.suffix.lower() in {".jpg", ".png", ".pt", ".safetensors", ".whl"} else ZIP_DEFLATED
            zipped.write(path, relative, compress_type=compression)
        for relative, payload in docs.items():
            zipped.writestr(relative, payload)
        zipped.writestr(MANIFEST, checksum)
    with ZipFile(temporary) as zipped:
        if set(zipped.namelist()) != set(listed) | {MANIFEST}:
            raise ValueError("ZIP 成员集合有误")
        for relative, digest in listed.items():
            with zipped.open(relative) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"ZIP 成员校验失败：{relative}")
    temporary.rename(output)
    with output.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    print(json.dumps({"zip": str(output), "verified_members": len(listed), "bytes": output.stat().st_size,
                      "sha256": digest}, ensure_ascii=False))


if __name__ == "__main__":
    main()
