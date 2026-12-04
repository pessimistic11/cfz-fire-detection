"""Run the two finals CLI modes and preserve independently checkable evidence."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


WORK = Path(__file__).resolve().parent
PACKAGE = WORK / "提交材料_20261118"
ENTRY = PACKAGE / "01-代码/predict_20261118.py"
DATA = PACKAGE / "04-自测数据与结果"
MANIFEST = DATA / "自测图片清单_20261118.json"
LOCK = WORK / "决赛技术基线锁定_20261118.json"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def reject_duplicates(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("JSON 含重复键")
    return result


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=reject_duplicates)


def write(path, doc):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(doc, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def predictions(path, expected):
    data = read(path)
    if set(data) != {"predictions"} or not isinstance(data["predictions"], dict):
        raise ValueError(f"JSON 外层结构不合规：{path}")
    labels = data["predictions"]
    if set(labels) != set(expected) or any(type(x) is not int or x not in (0, 1) for x in labels.values()):
        raise ValueError(f"相对路径或分类值不合规：{path}")
    return labels


def transient_startup_failure(detail):
    if detail["stdout"]:
        return None
    code = detail["returncode"] & 0xFFFFFFFF
    error = detail["stderr"].casefold()
    if code == 0x80000003 and not error:
        return "windows_breakpoint"
    if code == 1 and "winerror 1114" in error and "shm.dll" in error and "torch" in error:
        return "torch_dll_initialization"
    return None


def verified_inputs():
    lock = read(LOCK)
    for relative, digest in lock["frozen_files_sha256"].items():
        if sha(PACKAGE / relative) != digest:
            raise ValueError(f"基线已改变：{relative}")
    data = read(MANIFEST)
    if data["frozen_baseline_sha256"] != sha(LOCK) or data["count"] != 200:
        raise ValueError("图片清单未绑定同一基线")
    image_dir = DATA / "images"
    names = [record["path"] for record in data["images"]]
    if len({n.casefold() for n in names}) != 200 or set(names) != {p.name for p in image_dir.iterdir()}:
        raise ValueError("自测图片成员异常")
    if {Path(name).suffix for name in names} != {".jpg", ".png"}:
        raise ValueError("自测图片格式异常")
    for record in data["images"]:
        image = image_dir / record["path"]
        if not image.is_file() or image.stat().st_size != record["bytes"] or sha(image) != record["sha256"]:
            raise ValueError(f"图片校验失败：{image}")
    return image_dir, sorted(names)


class CliRuns:
    def __init__(self, out):
        self.out = out
        self.out.mkdir()
        block = self.out / "network_guard"
        block.mkdir()
        (block / "sitecustomize.py").write_text(
            "import os, sys\n"
            "def block_network(event, args):\n"
            "    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.sendto'}:\n"
            "        raise RuntimeError('Python network blocked by self-test harness: ' + event)\n"
            "sys.addaudithook(block_network)\n"
            "os.environ['CFZ_NETWORK_GUARD_ACTIVE'] = 'yes'\n", encoding="utf-8")
        self.env = os.environ.copy()
        self.env.update(PYTHONPATH=str(block), PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
                        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HOME=str(out / "empty_hf_cache"),
                        HF_HUB_DISABLE_TELEMETRY="1")
        self.env.pop("CFZ_NETWORK_GUARD_ACTIVE", None)
        probe = subprocess.run([sys.executable, "-B", "-c", "import os,socket; "
                                "assert os.environ.get('CFZ_NETWORK_GUARD_ACTIVE')=='yes'; "
                                "socket.getaddrinfo('localhost', 80)"], env=self.env, cwd=self.out,
                               capture_output=True, text=True, encoding="utf-8", timeout=20)
        if probe.returncode == 0 or "Python network blocked by self-test harness" not in probe.stderr:
            raise RuntimeError("Python 网络防护探针未通过")

    def run(self, arguments, *, name, output, expected=None, error_text=None):
        command = [sys.executable, "-B", str(ENTRY), *map(str, arguments), "--output", str(output)]
        for attempt in (1, 2, 3):
            start = time.perf_counter()
            process = subprocess.run(command, env=self.env, cwd=self.out, capture_output=True,
                                     text=True, encoding="utf-8", errors="replace",
                                     timeout=1200 if arguments[0] == "directory" else 180)
            elapsed = round(time.perf_counter() - start, 3)
            detail = {"name": name, "attempt": attempt, "returncode": process.returncode,
                      "wall_seconds": elapsed, "stdout": process.stdout.strip(), "stderr": process.stderr.strip()}
            if process.returncode == 0 and output.is_file():
                detail["output_sha256"] = sha(output)
            with (self.out / "cli_runs_20261118.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(detail, ensure_ascii=False) + "\n")
            # A blocked or failed image is never retried as a startup failure or given a default label.
            transient = transient_startup_failure(detail)
            if error_text is not None or not transient or output.exists() or attempt == 3:
                break
            print(json.dumps({"case": name, "startup_retry": attempt, "cause": transient}), flush=True)
            time.sleep(5 * attempt)
        if error_text is not None:
            if process.returncode == 0 or output.exists() or error_text not in process.stderr:
                raise RuntimeError(f"错误输入未正确拒绝：{name}，运行细节见日志")
            return {}, detail
        if process.returncode:
            raise RuntimeError(f"命令失败：{name}，退出码 {process.returncode}\n{process.stderr[-1800:]}")
        return predictions(output, expected), detail


def smoke(runs, image_dir, names):
    temp = runs.out / "small_input"
    temp.mkdir()
    for name in (names[0], names[-1]):
        shutil.copyfile(image_dir / name, temp / name)
    single_name = names[0]
    single, detail = runs.run(["single", "--image", image_dir / single_name], name="smoke_single",
                              output=runs.out / "smoke_single_20261118.json", expected=[single_name])
    batch, _ = runs.run(["directory", "--images", temp], name="smoke_directory_relocated",
                        output=runs.out / "smoke_directory_20261118.json", expected=[names[0], names[-1]])
    if single[single_name] != batch[single_name]:
        raise ValueError("同一图片换目录后预测不一致")
    runs.run(["single", "--image", temp / "missing.jpg"], name="smoke_missing",
             output=runs.out / "missing_must_fail_20261118.json", error_text="missing.jpg")
    corrupt = temp / "z_corrupt.png"
    corrupt.write_bytes(b"invalid PNG")
    runs.run(["directory", "--images", temp], name="smoke_corrupt",
             output=runs.out / "corrupt_must_fail_20261118.json", error_text=corrupt.name)
    result = {"pass": True, "tested": ["single", "directory", "relocated_same_label", "missing", "corrupt"],
              "python_network_guard": True, "single_wall_seconds": detail["wall_seconds"],
              "single_stdout": detail["stdout"]}
    write(runs.out / "工程冒烟回执_20261118.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def reuse_successful_prefix(previous_paths, names, destination):
    labels, completed, prior_failures, verified_logs = {}, [], [], []
    for previous in previous_paths:
        previous = previous.resolve(strict=True)
        log = previous / "cli_runs_20261118.jsonl"
        rows = [json.loads(line, object_pairs_hook=reject_duplicates)
                for line in log.read_text(encoding="utf-8").splitlines()]
        if not rows or not transient_startup_failure(rows[-1]):
            raise ValueError(f"缺少可恢复的已知终止事件：{previous}")
        source_dir = previous / "all_200_single_results"
        started_at = len(completed)
        for row in rows:
            index = len(completed)
            if index >= len(names) or row["name"] != names[index]:
                raise ValueError("前次自测日志没有按同一图序覆盖连续前缀")
            name = names[index]
            if row["returncode"] != 0:
                cause = transient_startup_failure(row)
                if not cause or row.get("output_sha256"):
                    raise ValueError(f"前次自测含未经解释的失败：{name}")
                prior_failures.append({"case": name, "cause": cause, "exit_code": row["returncode"]})
                continue
            source = source_dir / f"{index+1:03}.json"
            if sha(source) != row["output_sha256"]:
                raise ValueError(f"前次成功结果未通过日志 SHA-256 校验：{name}")
            label = predictions(source, [name])[name]
            report = json.loads(row["stdout"], object_pairs_hook=reject_duplicates)
            if (report["images"], report["fire"], report["safe"]) != (1, label, 1-label):
                raise ValueError(f"前次命令计数和 JSON 不一致：{name}")
            copy = destination / source.name
            shutil.copyfile(source, copy)
            if sha(copy) != row["output_sha256"]:
                raise ValueError(f"前次成功结果复制校验失败：{name}")
            labels[name] = label
            completed.append({"image": name, "output_sha256": row["output_sha256"],
                              "wall_seconds": row["wall_seconds"], "reused_verified_success": True})

        if {p.name for p in source_dir.iterdir()} != {f"{i:03}.json" for i in range(1, len(completed)+1)}:
            raise ValueError(f"前次连续单图结果目录含未登记成员：{previous}")
        for index, row in enumerate(completed[:started_at], 1):
            if sha(source_dir / f"{index:03}.json") != row["output_sha256"]:
                raise ValueError(f"前次尝试复制的旧输出校验不同：{previous}")
        verified_logs.append({"directory": previous.parent.name, "sha256": sha(log),
                              "new_success_count": len(completed)-started_at})
    evidence = {"successful_invocations_reused": len(completed), "first_failed_case": prior_failures[0]["case"],
                "prior_startup_failures": prior_failures, "verified_prior_cli_logs": verified_logs,
                "image_manifest_sha256": sha(MANIFEST), "frozen_baseline_sha256": sha(LOCK)}
    return labels, completed, evidence


def full(runs, image_dir, names, resume_prefix=None):
    start = time.perf_counter()
    single_dir = runs.out / "all_200_single_results"
    single_dir.mkdir()
    labels = {}
    completed = []
    resumed = None
    if resume_prefix:
        labels, completed, resumed = reuse_successful_prefix(resume_prefix, names, single_dir)
        write(runs.out / "单图续跑输入核验_20261118.json", resumed)
        print(json.dumps(resumed, ensure_ascii=False), flush=True)
    for index, name in enumerate(names, 1):
        if name in labels:
            continue
        target = single_dir / f"{index:03}.json"
        item, record = runs.run(["single", "--image", image_dir / name], name=name,
                                output=target, expected=[name])
        labels.update(item)
        completed.append({"image": name, "output_sha256": record["output_sha256"],
                          "wall_seconds": record["wall_seconds"]})
        if index == 1 or index % 10 == 0 or (resumed and index == resumed["successful_invocations_reused"] + 1):
            print(json.dumps({"single_passed": index, "total": 200,
                              "elapsed_seconds": round(time.perf_counter() - start, 1)}, ensure_ascii=False), flush=True)
    directory_output = runs.out / "整目录预测_20261118.json"
    directory_labels, detail = runs.run(["directory", "--images", image_dir], name="final_directory",
                                        output=directory_output, expected=names)
    mismatches = [name for name in names if labels[name] != directory_labels[name]]
    if mismatches:
        write(runs.out / "逐图不一致_20261118.json", mismatches)
        raise ValueError(f"单图与整目录不一致，共 {len(mismatches)} 张")
    single_output = runs.out / "单图预测汇总_20261118.json"
    write(single_output, {"predictions": labels})
    cli_events = (runs.out / "cli_runs_20261118.jsonl").read_text(encoding="utf-8").splitlines()
    current_startup_failures = []
    for line in cli_events:
        event = json.loads(line)
        cause = transient_startup_failure(event)
        if cause:
            current_startup_failures.append({"case": event["name"], "cause": cause, "exit_code": event["returncode"]})
    result = {
        "pass": True, "images": len(names), "single_cli_invocations": len(completed),
        "reused_successful_single_invocations": resumed["successful_invocations_reused"] if resumed else 0,
        "resume_evidence": resumed,
        "current_attempt_startup_failures": current_startup_failures,
        "directory_cli_invocations": 1, "exact_label_matches": len(names),
        "fire": sum(labels.values()), "safe": len(names)-sum(labels.values()),
        "single_output_sha256": sha(single_output), "directory_output_sha256": sha(directory_output),
        "image_manifest_sha256": sha(MANIFEST), "frozen_baseline_sha256": sha(LOCK),
        "python_socket_and_dns_guard": True, "python": platform.python_version(),
        "platform": platform.platform(), "seconds": round(time.perf_counter() - start, 3),
        "directory_statistics": json.loads(detail["stdout"].splitlines()[-1]),
        "dependencies": {name: importlib.metadata.version(name) for name in
                         ("torch", "torchvision", "transformers", "Pillow", "numpy", "safetensors", "huggingface_hub")},
        "finished_utc": datetime.now(timezone.utc).isoformat(), "individual_runs": completed,
    }
    summary = runs.out / "自测复现回执_20261118.json"
    write(summary, result)
    for source in (single_output, directory_output, summary):
        with source.open("rb") as in_handle, (DATA / source.name).open("xb") as out_handle:
            shutil.copyfileobj(in_handle, out_handle)
    print(json.dumps({k: v for k, v in result.items() if k != "individual_runs"}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "full"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume-prefix", type=Path, action="append", help="按时间顺序传入旧自测尝试目录，可重复")
    args = parser.parse_args()
    image_dir, names = verified_inputs()
    runs = CliRuns(args.out.resolve())
    if args.mode == "smoke":
        smoke(runs, image_dir, names)
    else:
        full(runs, image_dir, names, args.resume_prefix)


if __name__ == "__main__":
    main()
