"""Bind actual independent CLI outputs to the candidate delivery folder."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys

from 运行候选自测_20261124 import (
    DATA, ENTRY, IMAGE_DIR, MANIFEST, PACKAGE, WORK, predictions, read, sha, write,
)


DOCS = PACKAGE / "03-运行说明"
PINNED = {
    "01-代码/visual_inference_20261118.py": "0dc3fc8b4b3d71ffbee38dbe4ebfe0a99a68fc69874dc6736aba6ad46fd34283",
    "02-权重/models/FINAL_VISUAL/last.pt": "ccfb5614a3b3629065370706f868bbc0632fdaa62f851c1a63e7561e7bb97b54",
    "02-权重/vision_weights/model.safetensors": "fcd690bc85ff3e26308b41467de7871b8a22dc5e28ca64f67cde13bee8dea215",
    "02-权重/pack_config.json": "394f43d016c0e55bd80366bc4451ff7fb80a5bc929373766c256e785f81b9c9e",
    "02-权重/vision_weights/config.json": "b1b2481aa448d0cd29001bcf5244e72fa8f916dd8348bd18abf9e5533105b96c",
}


def verified_call(run, index, receipt, args, names):
    output = (run / receipt["output_path"]).resolve(strict=True)
    folder = run / "calls" / f"{index:03d}"
    if output.name != "prediction.json" or output.parent.parent != folder or not output.is_relative_to(run):
        raise ValueError(f"调用 {index} 的原始输出路径有误")
    if (
        receipt["pass"] is not True or receipt["returncode"] != 0
        or read(output.parent / "receipt.json") != receipt
        or sha(output) != receipt["output_sha256"]
        or receipt["command"][1:] != [str(ENTRY), *args, "--output", str(output)]
        or datetime.fromisoformat(receipt["finished_utc"]) <= datetime.fromisoformat(receipt["started_utc"])
    ):
        raise ValueError(f"调用 {index} 的进程凭证或输出不匹配")
    stdout = read(output.parent / "stdout.log")
    labels = predictions(output, names)
    if stdout["images"] != len(labels) or stdout["fire"] != sum(labels.values()):
        raise ValueError(f"调用 {index} 的标准输出与 JSON 不匹配")
    return labels, {
        "returncode": 0, "started_utc": receipt["started_utc"], "finished_utc": receipt["finished_utc"],
        "elapsed_seconds": receipt["seconds"], "inference_summary": stdout, "output_sha256": sha(output),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    inputs = read(run / "inputs.json")
    results = read(run / "comparison.json")
    if (
        results.get("pass") is not True or results["matching_predictions"] != 200
        or results["single_runs"] != 200 or results["directory_runs"] != 1
        or len(results["single_receipts"]) != 200 or results["disagreements"]
        or results["inputs_sha256"] != sha(run / "inputs.json")
    ):
        raise ValueError("候选还未通过 200 张真实复跑")
    if any(sha(WORK / relative) != digest for relative, digest in inputs["input_sha256"].items()):
        raise ValueError("自测期间代码、数据清单或权重发生变化")
    if any(sha(PACKAGE / relative) != digest for relative, digest in PINNED.items()):
        raise ValueError("V_official 模型工件与冻结版不符")
    names = sorted(row["path"] for row in read(MANIFEST)["images"])
    if len(set(names)) != len(names) or len(names) != 200:
        raise ValueError("冻结图片清单错误")
    singles = {}
    per_image = {}
    for index, (name, receipt) in enumerate(zip(names, results["single_receipts"], strict=True), 1):
        labels, verified = verified_call(
            run, index, receipt, ["single", "--image", str(IMAGE_DIR / name), "--image-root", str(IMAGE_DIR)], {name},
        )
        singles.update(labels)
        per_image[name] = verified
    directory, dir_receipt = verified_call(
        run, 201, results["directory_receipt"], ["directory", "--images", str(IMAGE_DIR)], set(names),
    )
    if singles != directory or singles != predictions(run / "single_aggregate.json", set(names)):
        raise ValueError("逐图对照复算不一致")
    offline = WORK / "纯离线整目录复跑_20261124"
    if (
        "CFZ self-test network and DNS audit blocked" not in (offline / "network_guard_probe.log").read_text(encoding="utf-8")
        or predictions(offline / "prediction.json", set(names)) != directory
    ):
        raise ValueError("纯离线整目录复跑未通过")
    offline_check = read(WORK / "独立复装验收_正负样例_20261124/receipt.json")
    if offline_check.get("pass") is not True or set(offline_check["relabeling"].values()) != {0, 1}:
        raise ValueError("独立复装正负样例复核未通过")

    fire = sum(singles.values())
    no_fire = len(names) - fire
    retried = sum(1 for path in (run / "calls").glob("*/attempt_2") if path.is_dir())
    maximum = max(row["inference_summary"]["peak_cuda_reserved_mib"] for row in [*per_image.values(), dir_receipt])
    start = datetime.fromisoformat(results["started_utc"])
    end = datetime.fromisoformat(results["finished_utc"])
    elapsed = round((end - start).total_seconds(), 1)
    sentence = f"实际运行单图入口 200 次、整目录入口 1 次，标签逐图一致 200/200。两份结果均为有火 {fire} 张、安全 {no_fire} 张。"

    single_target = DATA / "单图预测汇总_20261118.json"
    directory_target = DATA / "整目录预测_20261118.json"
    receipt_target = DATA / "自测复现回执_20261124.json"
    report_target = DATA / "自测运行简报_20261124.md"
    environment_target = DOCS / "Windows实装版本_20261124.txt"
    verification_target = WORK / "候选技术包验收_20261124.json"
    if any(path.exists() for path in (
        single_target, directory_target, receipt_target, report_target, environment_target, verification_target,
    )):
        raise FileExistsError("已有候选验收产物")

    for source, target in (
        (run / "single_aggregate.json", single_target),
        (run / results["directory_receipt"]["output_path"], directory_target),
        (WORK / "Windows纯离线复装pipfreeze_20261124.txt", environment_target),
    ):
        shutil.copyfile(source, target)
    write(receipt_target, {
        "candidate": "V_official_T0963_WHOLE_HSV", "pass": True, "single_runs": 200, "directory_runs": 1,
        "matching_predictions": 200, "fire": fire, "no_fire": no_fire, "retried_calls": retried,
        "batch_worker_count": inputs["single_workers"], "elapsed_seconds": elapsed,
        "peak_cuda_reserved_mib": maximum, "started_utc": start.isoformat(), "finished_utc": end.isoformat(),
        "single_output_sha256": sha(single_target), "directory_output_sha256": sha(directory_target),
        "single_receipts_by_filename": per_image, "directory_receipt": dir_receipt,
        "fresh_offline_directory_matching": len(names),
        "fresh_offline_directory_sha256": sha(offline / "prediction.json"),
        "legacy_color_and_renamed_image_checks": offline_check,
    })
    report_target.write_text(
        "# CFZ 决赛 0.963 版本 200 图自测简报\n\n"
        f"2026 年 11 月 24 日。本次使用提交包中的 V_official 权重和 0.963 + 整图 HSV 固定规则。{sentence}\n\n"
        f"- 单图由 {inputs['single_workers']} 个槽位运行，每张启动独立的 Python 推理进程。"
        f"完成单图后运行一次整目录入口。总耗时约 {elapsed / 60:.1f} 分钟，记录到 {retried} 次调用重试。\n"
        f"- 自测设备是 RTX 4060 Laptop，PyTorch 峰值 CUDA 保留显存 {maximum:.1f} MiB。\n"
        "- Windows 新环境从包内 wheels 离线安装。在全新 Hugging Face 缓存和 Python 网络/DNS 阻断下，"
        "整目录复跑与提交结果一致 200/200；改名及子目录中的正负样例结果一致。\n"
        "- 各次调用的时间、进程退出码与原始输出哈希见同目录回执。测试图片只用于比较同一入口两种调用方式。\n",
        encoding="utf-8", newline="\n",
    )
    listed = [p for p in PACKAGE.rglob("*") if p.is_file()]
    hashes = {p.relative_to(PACKAGE).as_posix(): sha(p) for p in sorted(listed)
              if p != DOCS / "SHA256SUMS_20261118.txt" and p != DOCS / "README.md"}
    readme_hashes = [f"{digest}  {relative}" for relative, digest in sorted(hashes.items())
                     if relative.startswith(("01-代码/", "02-权重/", "04-自测数据与结果/images/"))]
    template = (WORK / "README模板_20261124.md").read_text(encoding="utf-8")
    readme = DOCS / "README.md"
    readme.write_text(template.replace("{{SELFTEST}}", sentence).replace("{{CHECKSUMS}}", "\n".join(readme_hashes)),
                      encoding="utf-8", newline="\n")
    hashes["03-运行说明/README.md"] = sha(readme)
    checksum = DOCS / "SHA256SUMS_20261118.txt"
    checksum.write_text("".join(f"{digest}  {relative}\n" for relative, digest in sorted(hashes.items())),
                        encoding="utf-8", newline="\n")
    verified = json.loads(subprocess.check_output([sys.executable, "-B", str(DOCS / "verify_20261118.py")],
                                                  encoding="utf-8"))
    if not verified["pass"] or verified["matching_images"] != 200 or verified["fire"] != fire:
        raise ValueError("技术包独立校验未通过")
    write(verification_target, {**verified, "package": PACKAGE.name, "sha256sums": sha(checksum),
                                "single_runs": 200, "directory_runs": 1, "seconds": elapsed,
                                "peak_cuda_reserved_mib": maximum, "fresh_offline_directory_matching": len(names)})
    print(json.dumps(read(verification_target), ensure_ascii=False))


if __name__ == "__main__":
    main()
