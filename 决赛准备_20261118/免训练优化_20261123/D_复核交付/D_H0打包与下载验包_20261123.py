"""Build the sealed H0 package in D's directory and verify an independently downloaded copy."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
PACKER = BASE / "生成正式决赛ZIP_20261118.py"
SOURCE = BASE / "提交材料_20261118"
TECH = HERE / "H0_封存技术包"
FORMS = BASE / "签字与报名材料_20261118"
TEAM = FORMS / "CFZ决赛队伍信息核对表_20261118.pdf"
DRAFT = FORMS / "CFZ决赛承诺书_签字前核对稿_统一版式_20261118.pdf"
NAME = "算法挑战赛_CFZ_陈乐观_决赛材料.zip"
FINAL = HERE / NAME
MANIFEST = "03-运行说明/SHA256SUMS_20261118.txt"
VERIFY = "03-运行说明/verify_20261118.py"
EXTRAS = {"05-承诺书/全队签字承诺书.pdf", "06-信息核对表/队伍信息核对表.pdf"}
EXPECTED = {"pass": True, "checksummed_files": 217, "matching_images": 200, "fire": 49, "safe": 151}


def sha(path):
    with path.open("rb") as content:
        return hashlib.file_digest(content, "sha256").hexdigest()


def record(name, payload, *, replace=False):
    payload["checked_at_bjt"] = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    with (HERE / name).open("w" if replace else "x", encoding="utf-8", newline="\n") as out:
        json.dump(payload, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(json.dumps(payload, ensure_ascii=False))


def load_manifest(root):
    lines = (root / MANIFEST).read_text(encoding="utf-8").splitlines()
    listed = {path: digest for digest, path in (line.split("  ", 1) for line in lines)}
    if len(lines) != len(listed) or len(listed) != 217:
        raise ValueError("封存清单数量或文件名重复")
    if any(Path(p).is_absolute() or ".." in Path(p).parts for p in listed):
        raise ValueError("封存清单存在越界路径")
    return listed


def technical_manifest():
    listed = load_manifest(TECH)
    if set(listed) | {MANIFEST} != {p.relative_to(TECH).as_posix() for p in TECH.rglob("*") if p.is_file()}:
        raise ValueError("打包暂存目录与封存清单不符")
    return listed


def stage_sealed_source():
    listed = load_manifest(SOURCE)
    expected = set(listed) | {MANIFEST}
    source_files = {p.relative_to(SOURCE).as_posix() for p in SOURCE.rglob("*") if p.is_file()}
    if not expected <= source_files:
        raise ValueError("源目录缺少封存文件")
    if not TECH.exists():
        with TemporaryDirectory(prefix="D_H0暂存_", dir=HERE) as temporary:
            staged = Path(temporary) / "sealed"
            for relative in sorted(expected):
                destination = staged / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(SOURCE / relative, destination)
            for relative in EXTRAS:
                (staged / relative).parent.mkdir(exist_ok=True)
            run_verification(staged, EXPECTED)
            staged.rename(TECH)
    if load_manifest(TECH) != listed or sha(TECH / MANIFEST) != sha(SOURCE / MANIFEST):
        raise ValueError("暂存清单与原始清单不符")
    return sorted(source_files - expected)


def run_verification(root, expected):
    result = json.loads(subprocess.check_output([sys.executable, "-B", "-X", "utf8", str(root / VERIFY)],
                                                cwd=HERE, text=True, encoding="utf-8"))
    if result != expected:
        raise ValueError(f"复现校验不符：{result}")
    return result


def preflight():
    excluded = stage_sealed_source()
    listed = technical_manifest()
    locked = json.loads((BASE / "决赛技术基线锁定_20261118.json").read_text(encoding="utf-8"))
    if any(listed[p] != digest for p, digest in locked["frozen_files_sha256"].items()):
        raise ValueError("技术清单与 H0 冻结记录不符")
    roster = PdfReader(TEAM)
    if roster.is_encrypted or len(roster.pages) != 1:
        raise ValueError("队伍信息核对表须为可读 PDF")
    text = roster.pages[0].extract_text()
    fields = ("学校名称", "组别", "队伍名称", "队长姓名", "队长手机号", "队员姓名", "指导教师姓名")
    if any(k not in text for k in fields) or not re.search(r"(?<!\d)1\d{10}(?!\d)", text):
        raise ValueError("队伍信息表字段不全")
    draft = PdfReader(DRAFT)
    if draft.is_encrypted or len(draft.pages) != 1:
        raise ValueError("承诺书签字前稿不可读")
    check = run_verification(TECH, EXPECTED)
    sealed_bytes = sum((TECH / p).stat().st_size for p in [*listed, MANIFEST])
    record("D_H0打包预检_20261123.json", {
        "tech": check, "tech_root": str(TECH), "source_root": str(SOURCE), "unlisted_source_files": excluded, "tech_manifest_sha256": sha(TECH / MANIFEST),
        "locked_files_match": len(locked["frozen_files_sha256"]), "locked_threshold": locked["threshold"],
        "sealed_bytes": sealed_bytes, "local_free_bytes": shutil.disk_usage(HERE).free,
        "roster_pdf": str(TEAM), "roster_sha256": sha(TEAM), "roster_fields_checked": list(fields),
        "unsigned_draft_sha256": sha(DRAFT), "packer_sha256": sha(PACKER),
        "final_zip": str(FINAL), "final_zip_exists": FINAL.is_file(),
    }, replace=True)


def inspect_zip(path, listed):
    expected_paths = set(listed) | {MANIFEST} | EXTRAS
    with ZipFile(path) as archive:
        files = archive.namelist()
        if len(files) != len(expected_paths) or set(files) != expected_paths:
            raise ValueError("ZIP 成员集合不符")
        if len({p.partition("/")[0] for p in files}) != 6:
            raise ValueError("ZIP 一级目录数量错误")
        actual = dict((relative, digest) for digest, relative in (line.split("  ", 1) for line in
                      archive.read(MANIFEST).decode("utf-8").splitlines()))
        if set(actual) != set(listed) | EXTRAS or any(actual[p] != sha256 for p, sha256 in listed.items()):
            raise ValueError("ZIP 中的清单与 H0 基线不符")
        for relative, digest in actual.items():
            with archive.open(relative) as data:
                if hashlib.file_digest(data, "sha256").hexdigest() != digest:
                    raise ValueError(f"ZIP 成员哈希不符：{relative}")
        for relative in EXTRAS:
            with archive.open(relative) as stream:
                pdf = PdfReader(stream)
                if pdf.is_encrypted or len(pdf.pages) != 1:
                    raise ValueError(f"PDF 页数或可读性不符：{relative}")
        return len(actual)


def pack(signed):
    if sha(signed) == sha(DRAFT):
        raise ValueError("签字扫描件与签字前稿字节相同")
    stage_sealed_source()
    spec = importlib.util.spec_from_file_location("official_packer", PACKER)
    packer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packer)
    packer.WORK = HERE
    packer.PACKAGE = TECH
    argv = sys.argv
    try:
        sys.argv = [str(PACKER), "--signed", str(signed), "--team", str(TEAM)]
        packer.main()
    finally:
        sys.argv = argv
    count = inspect_zip(FINAL, technical_manifest())
    record("D_正式ZIP校验_20261123.json", {
        "zip": str(FINAL), "sha256": sha(FINAL), "bytes": FINAL.stat().st_size,
        "manifest_checked_members": count, "signed_pdf_sha256": sha(signed), "roster_pdf_sha256": sha(TEAM),
    })


def verify_download(downloaded):
    downloaded = downloaded.resolve(strict=True)
    if downloaded.samefile(FINAL) or downloaded.name != NAME:
        raise ValueError("请提供独立会话下载的同名 ZIP 路径")
    digest = sha(downloaded)
    if digest != sha(FINAL):
        raise ValueError("下载 ZIP 与本地正式 ZIP 的 SHA-256 不符")
    count = inspect_zip(downloaded, technical_manifest())
    with TemporaryDirectory(prefix="D_独立下载解包_", dir=HERE) as root:
        with ZipFile(downloaded) as archive:
            archive.extractall(root)
        checks = run_verification(Path(root), {**EXPECTED, "checksummed_files": count})
    record("D_独立下载校验_20261123.json", {
        "downloaded_zip": str(downloaded), "sha256_matches_local": True, "sha256": digest,
        "bytes": downloaded.stat().st_size, "fresh_extract_check": checks,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    commands.add_parser("preflight")
    build = commands.add_parser("pack")
    build.add_argument("--signed", type=Path, required=True)
    download = commands.add_parser("verify-download")
    download.add_argument("--downloaded", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "preflight":
        preflight()
    elif args.stage == "pack":
        pack(args.signed.resolve(strict=True))
    else:
        verify_download(args.downloaded)
