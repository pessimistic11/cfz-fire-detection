"""Run the candidate's real single-image and directory CLIs and retain their outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


WORK = Path(__file__).resolve().parent
PACKAGE = WORK / "提交材料_20261118"
ENTRY = PACKAGE / "01-代码/predict_20261118.py"
DATA = PACKAGE / "04-自测数据与结果"
IMAGE_DIR = DATA / "images"
MANIFEST = DATA / "自测图片清单_20261118.json"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("JSON 包含重复键")
    return result


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def predictions(path, expected):
    document = read(path)
    if set(document) != {"predictions"} or not isinstance(document["predictions"], dict):
        raise ValueError(f"预测 JSON 格式错误：{path}")
    labels = document["predictions"]
    if set(labels) != expected or any(type(label) is not int or label not in (0, 1) for label in labels.values()):
        raise ValueError(f"预测 JSON 成员或标签错误：{path}")
    return labels


def now():
    return datetime.now(timezone.utc).isoformat()


def run_cli(index, arguments, names, run_dir, timeout, environment):
    folder = run_dir / "calls" / f"{index:03d}"
    folder.mkdir()
    for attempt in range(1, 3):
        result_dir = folder / f"attempt_{attempt}"
        result_dir.mkdir()
        output = result_dir / "prediction.json"
        invocation = [sys.executable, str(ENTRY), *arguments, "--output", str(output)]
        started = now()
        timer = time.perf_counter()
        try:
            process = subprocess.run(
                invocation, cwd=PACKAGE, env=environment, capture_output=True, timeout=timeout,
                encoding="utf-8", errors="replace", check=False,
            )
        except subprocess.TimeoutExpired as error:
            write(result_dir / "receipt.json", {"command": invocation, "started_utc": started,
                "finished_utc": now(), "timeout_seconds": error.timeout, "pass": False})
            raise
        (result_dir / "stdout.log").write_text(process.stdout, encoding="utf-8")
        (result_dir / "stderr.log").write_text(process.stderr, encoding="utf-8")
        receipt = {"command": invocation, "started_utc": started, "finished_utc": now(),
                   "seconds": round(time.perf_counter() - timer, 3), "returncode": process.returncode}
        if process.returncode == 0:
            labels = predictions(output, names)
            receipt["output_path"] = output.relative_to(run_dir).as_posix()
            receipt["output_sha256"] = sha(output)
            receipt["pass"] = True
            write(result_dir / "receipt.json", receipt)
            return labels, receipt
        receipt["pass"] = False
        write(result_dir / "receipt.json", receipt)
        detail = (process.stderr + process.stdout).lower()
        transient = any(fragment in detail for fragment in ("winerror 1455", "winerror 1114", "cuda out of memory", "paging file"))
        if not transient or attempt == 2:
            raise RuntimeError(f"调用 {index} 返回 {process.returncode}，见 {result_dir}")
        time.sleep(4)
    raise AssertionError("无法完成推理调用")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    run_dir = args.out.resolve()
    (run_dir / "calls").mkdir(parents=True)
    environment = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                       PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")

    manifest = read(MANIFEST)
    rows = sorted(manifest["images"], key=lambda row: row["path"])
    names = [row["path"] for row in rows]
    if manifest["count"] != len(names) or len({name.casefold() for name in names}) != 200:
        raise ValueError("预期 200 张互不重复的冻结自测图片")
    if {item.name for item in IMAGE_DIR.iterdir()} != set(names):
        raise ValueError("图片目录成员与冻结清单不一致")
    for row in rows:
        path = IMAGE_DIR / row["path"]
        if path.stat().st_size != row["bytes"] or sha(path) != row["sha256"]:
            raise ValueError(f"自测图片字节与清单不一致：{row['path']}")
    bound_files = [*sorted((PACKAGE / "01-代码").glob("*.py")),
                   *sorted(p for p in (PACKAGE / "02-权重").rglob("*") if p.is_file()),
                   MANIFEST, Path(__file__).resolve()]
    input_hashes = {path.relative_to(WORK).as_posix(): sha(path) for path in bound_files}
    start = now()
    write(run_dir / "inputs.json", {"started_utc": start, "input_sha256": input_hashes,
                                    "count": len(names), "single_workers": args.workers})

    def single(item):
        index, name = item
        return run_cli(index, ["single", "--image", str(IMAGE_DIR / name), "--image-root", str(IMAGE_DIR)],
                       {name}, run_dir, 240, environment)

    labels = {}
    receipts = []
    print(f"已核验 {len(names)} 张输入，开始真实单图 CLI，worker={args.workers}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for completed, (result, receipt) in enumerate(pool.map(single, enumerate(names, 1)), 1):
            labels.update(result)
            receipts.append(receipt)
            if completed % 10 == 0:
                print(f"单图 {completed}/{len(names)}", flush=True)

    print("开始真实整目录 CLI", flush=True)
    directory_labels, directory_receipt = run_cli(
        201, ["directory", "--images", str(IMAGE_DIR)], set(names), run_dir, 900, environment,
    )
    changed = [name for name in names if labels[name] != directory_labels[name]]
    write(run_dir / "single_aggregate.json", {"predictions": labels})
    write(run_dir / "comparison.json", {
        "pass": not changed, "started_utc": start, "finished_utc": now(),
        "single_runs": len(receipts), "directory_runs": 1, "independent_predictions": len(labels),
        "matching_predictions": len(names) - len(changed), "disagreements": changed,
        "fire": sum(labels.values()), "no_fire": len(names) - sum(labels.values()),
        "inputs_sha256": sha(run_dir / "inputs.json"), "single_receipts": receipts,
        "directory_receipt": directory_receipt,
    })
    print(f"一致 {len(names)-len(changed)}/{len(names)}，有火 {sum(labels.values())}", flush=True)
    return 1 if changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
