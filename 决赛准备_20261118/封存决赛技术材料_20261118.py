"""Seal the checked technical materials after fresh GPU self-testing."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys


WORK = Path(__file__).resolve().parent
PACKAGE = WORK / "提交材料_20261118"
DOCS = PACKAGE / "03-运行说明"
DATA = PACKAGE / "04-自测数据与结果"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def exclusive_text(path, content):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(content)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--anchor", required=True, type=Path)
    cli.add_argument("--smoke", required=True, type=Path)
    args = cli.parse_args()
    anchor = json.loads(args.anchor.read_text(encoding="utf-8"))
    smoke = json.loads(args.smoke.read_text(encoding="utf-8"))
    selftest = json.loads((DATA / "自测复现回执_20261118.json").read_text(encoding="utf-8"))
    if not all(doc.get("pass") is True for doc in (anchor, smoke, selftest)):
        raise ValueError("锚点、冒烟或正式自测尚未通过")
    if (selftest["single_cli_invocations"], selftest["directory_cli_invocations"],
            selftest["exact_label_matches"]) != (200, 1, 200):
        raise ValueError("自测运行次数或逐图一致性异常")

    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--local"], text=True)
    lines = [line.strip() for line in freeze.splitlines() if line.strip()]
    if not lines or any("==" not in line for line in lines):
        raise ValueError("依赖未完全锁定")
    exclusive_text(DOCS / "requirements_windows_20261118.txt", "\n".join(lines) + "\n")
    exclusive_text(DOCS / "requirements_common_20261118.txt", "\n".join(
        line for line in lines if line.split("==", 1)[0].lower() not in {"torch", "torchvision"}) + "\n")

    summary = selftest["directory_statistics"]
    resume_note = ""
    if selftest.get("resume_evidence"):
        evidence = selftest["resume_evidence"]
        failure_count = len(evidence["prior_startup_failures"]) + len(selftest.get("current_attempt_startup_failures", []))
        resume_note = (f"单图运行期间记录 {failure_count} 次 Windows 进程或 DLL 初始化中断。"
                       f"保留现场后校验并沿用此前 {evidence['successful_invocations_reused']} 份成功输出，"
                       "同一套代码、权重和图片继续逐图实跑其余成员。\n\n")
    log = (
        "# 200 图自测运行简报\n\n"
        f"运行完成 UTC {selftest['finished_utc']}。Windows 与 Python {selftest['python']}，"
        f"{anchor['gpu']}，PyTorch {anchor['torch']}，CUDA {anchor['cuda']}。\n\n"
        f"单图入口独立进程 {selftest['single_cli_invocations']} 次，整目录入口 {selftest['directory_cli_invocations']} 次。"
        f"逐图一致 {selftest['exact_label_matches']}/200。预测有火 {selftest['fire']} 张、无火 {selftest['safe']} 张。"
        f"整目录入口耗时 {summary['seconds']:.3f} 秒，PyTorch 峰值 CUDA 保留显存 {summary['peak_cuda_reserved_mib']:.1f} MiB。\n\n"
        f"{resume_note}"
        "验收脚本为每个子进程启用 Python socket 与 DNS 审核阻断，使用隔离的 Hugging Face 缓存位置。"
        "工程复核还测试了图片移出原目录、缺图和损坏图片。自测没有真实标签，数量用于复跑核对。\n\n"
        f"单图汇总 SHA-256 `{selftest['single_output_sha256']}`\n\n"
        f"整目录输出 SHA-256 `{selftest['directory_output_sha256']}`\n"
    )
    exclusive_text(DATA / "自测运行简报_20261118.md", log)

    code_weights = sorted(p for prefix in ("01-代码", "02-权重")
                          for p in (PACKAGE / prefix).rglob("*") if p.is_file())
    images = json.loads((DATA / "自测图片清单_20261118.json").read_text(encoding="utf-8"))["images"]
    sections = ["\n## 本包校验值\n\n", "各路径相对于提交包根目录。\n\n", "```text\n"]
    sections.extend(f"{sha(path)}  {path.relative_to(PACKAGE).as_posix()}\n" for path in code_weights)
    sections.append("```\n\n<details>\n<summary>200 张自测图片 SHA-256</summary>\n\n```text\n")
    sections.extend(f"{row['sha256']}  04-自测数据与结果/images/{row['path']}\n" for row in images)
    sections.append("```\n\n</details>\n")
    with (DOCS / "README.md").open("a", encoding="utf-8", newline="\n") as handle:
        handle.writelines(sections)

    manifest = DOCS / "SHA256SUMS_20261118.txt"
    items = sorted(p for p in PACKAGE.rglob("*") if p.is_file() and p != manifest)
    exclusive_text(manifest, "".join(f"{sha(p)}  {p.relative_to(PACKAGE).as_posix()}\n" for p in items))
    verdict = json.loads(subprocess.check_output([sys.executable, "-B", str(DOCS / "verify_20261118.py")],
                                                text=True, encoding="utf-8"))
    if verdict.get("pass") is not True:
        raise ValueError("独立包校验失败")
    status = {"status": "TECHNICAL_READY_SIGNATURE_AND_TEAM_FORM_PENDING", "verified": verdict,
              "sha256sums_sha256": sha(manifest), "sealed_utc": datetime.now(timezone.utc).isoformat()}
    exclusive_text(WORK / "决赛技术材料验收_20261118.json", json.dumps(status, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(status, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
