"""R联审 AD-01/D-02 联验（CPU）：D直接消费A实际产物 + A格式合成树全套必拒负例。

PART A 消费A真实产物（只读）：
  - plan31（16+15）/ plan5313（512×10+193）严格读取
  - attempt2/run21 11片真实树逐片 bundle 严格校验（artifact逐件重哈希）
  - attempt2/merge3 新合并回执严格读取：唯一pending=A-05字段（A修复前的已知状态）
PART B 合成A格式树（逐字段同A形状）：
  正例 engineering(31图2片)+official(5313图11片) 必过
  负例（全新副本、真实CLI子进程，必须非零退出）：重复片ID/重复片目录/负ID/越界ID/缺片、
  非VERIFIED、state回执漂移、回执candidate漂移、缺分支原始CSV、缺分支回执、分支分数漂移、
  环境/源码/计划/entry绑定漂移、合并positive漂移、official缺R、R字段错、R SHA漂移、
  formal标志被关、假entry、工程fixture树冒充official、official manifest错绑。
全部CPU，无GPU、无模型、无A代码导入；正式输出回执到D_acceptance目录。
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path("C:/Users/34756/Desktop/人工智能挑战赛").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.competition_acceptance_20261014.a_schema_20261014 import (  # noqa: E402
    C1_ENTRY_MODULE,
    REVIEW_REQUIRED_FIELDS,
    load_a_merged_receipt,
    load_a_plan,
    load_a_shard_bundle,
)
from scripts.competition_acceptance_20261014.acceptance_core_20261014 import (  # noqa: E402
    C1_COMBINED_LOGICAL_SHA,
    C1_COMBINED_MANIFEST_SHA,
    C1_THRESHOLD_REPR,
    AcceptanceFailure,
    sha256_file,
)

PYTHON = sys.executable
A_ROOT = Path("F:/AI/fire_project/runs/competition_day_20261014/A_engineering")
ATTEMPT2 = A_ROOT / "cpu_battery" / "attempt2_20261014"
RESULT_DIR = Path("F:/AI/fire_project/runs/competition_day_20261014/"
                  "D_acceptance/attempt1_20261014/ad01_joint_20261014")
C1_PACKAGE = ("F:/AI/fire_project/dist/c1_combined_delivery_20261011/"
              "package_attempt3/c1_combined_20261011")

REAL_SOURCE_SHA = "9c85819de28a4b2e64be31815021d164ca6a843d95e0d28b651f594fac884dd0"
REAL_ENV_SUMMARY = None
REAL_INTERPRETER = "F:/AI/fire_yolo/Scripts/python.exe"
A_SOURCE_DIR = str(PROJECT_ROOT / "scripts" / "competition_execution_20261014")

DETAIL_COLUMNS = ["file_name", "old_visual_score", "ext_visual_score", "c1_score",
                  "threshold", "label"]


def object_sha(value):
    import hashlib
    raw = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def fusion(p_old, p_ext):
    return (p_old + p_ext) / 2.0


def label_of(c1):
    return int(c1 >= 0.013605316169559956)


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="")
    return path


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")
    return path


def write_csv(path, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=DETAIL_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return write_text(path, buffer.getvalue())


def scores_for(i):
    p_old = (0.010 * (i % 97 + 1)) % 1.0
    p_ext = (0.017 * (i % 89 + 1)) % 1.0
    return p_old, p_ext, fusion(p_old, p_ext), label_of(fusion(p_old, p_ext))


def build_tree(root, mode):
    """A-format synthetic tree; engineering=31/2(16+15), official=5313/11(512x10+193)."""
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    count = 31 if mode == "engineering" else 5313
    split = [16, 15] if mode == "engineering" else [512] * 10 + [193]
    document_mode = mode  # plan/receipt documents carry A's vocabulary
    if mode == "official":
        document_mode = "formal"
    names = ["syn_%05d.jpg" % i for i in range(count)]
    entry = {"module": C1_ENTRY_MODULE,
             "package": C1_PACKAGE, "candidate": "C1",
             "threshold_repr": C1_THRESHOLD_REPR}
    manifest_path = manifest_csv = None
    manifest_entry = {"path": None, "sha256": None, "count": None}
    if mode == "official":
        records = [{"file_name": name, "sha256": format(i, "064x"),
                    "bytes": 1000 + i, "zip_crc32": "%08x" % i,
                    "width": 2560, "height": 1440, "mode": "RGB"}
                   for i, name in enumerate(names)]
        manifest_path = write_json(root / "test_manifest_20261014.json", {
            "schema_version": 1, "scope": "official_test_release_20261014",
            "count": count, "records": records, "pdf_sha256": "b" * 64,
            "zip_sha256": "c" * 64, "candidate": "C1",
            "threshold": float(C1_THRESHOLD_REPR),
            "model_logical_sha256": C1_COMBINED_LOGICAL_SHA,
            "synthetic_fixture": True})
        with (root / "test_manifest_20261014.csv").open("w", encoding="utf-8",
                                                        newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        manifest_csv = root / "test_manifest_20261014.csv"
        manifest_entry = {"path": str(manifest_path),
                          "sha256": sha256_file(manifest_path), "count": count}
    shards = []
    cursor = 0
    for index, size in enumerate(split):
        slice_names = names[cursor:cursor + size]
        cursor += size
        members = [[name, format(int(name[4:-4]), "064x")] for name in slice_names]
        paths = ["Q:\\synthetic_images\\" + name for name in slice_names]
        shards.append({"index": index, "name": "shard_%02d" % index,
                       "count": size, "names": slice_names,
                       "names_sha256": object_sha(slice_names),
                       "members": members,
                       "members_sha256": object_sha(members),
                       "paths": paths})
    ordered = [n for s in shards for n in s["names"]]
    all_paths = [p for s in shards for p in s["paths"]]
    plan = {"schema_version": 1,
            "scope": "competition_execution_20261014_plan",
            "mode": document_mode, "created_at_utc": "2026-10-14T00:00:00Z",
            "expect_count": count, "split": split, "shard_count": len(shards),
            "per_shard": max(split), "manifest": manifest_entry,
            "images_root": "Q:\\synthetic_images", "entry": entry,
            "names_sha256": object_sha(ordered),
            "paths_sha256": object_sha(all_paths),
            "shards": shards, "synthetic_fixture": True}
    plan_path = write_json(root / "chunk_plan_20261014.json", plan)
    plan_sha = sha256_file(plan_path)
    core = {"interpreter": REAL_INTERPRETER, "python_version_short": "3.11.0",
            "platform": "synthetic", "os": {"system": "Synthetic"},
            "machine": "AMD64", "packages": {"torch": "synthetic"},
            "cuda_available": False,
            "tf32_defaults": {"matmul_tf32": False, "cudnn_tf32": False},
            "gpu_nvidia_smi": []}
    env_path = write_json(root / "environment_20261014.json", {
        "schema_version": 1, "scope": "competition_execution_20261014_environment",
        "created_at_utc": "2026-10-14T00:00:00Z",
        "environment_sha256": object_sha(core), "core": core,
        "extra": {"synthetic": True}})
    env_sha = object_sha(core)
    snapshot = root / "source_snapshot"
    target = snapshot / "competition_acceptance_20261014"
    target.mkdir(parents=True, exist_ok=True)
    src_dir = PROJECT_ROOT / "scripts" / "competition_acceptance_20261014"
    for member in sorted(src_dir.glob("*.py")):
        shutil.copyfile(member, target / member.name)
    files = {}
    for path in sorted(target.rglob("*")):
        if path.is_file() and path.suffix == ".py":
            files[path.relative_to(snapshot).as_posix()] = sha256_file(path)
    source_path = write_json(root / "source_binding_20261014.json", {
        "root": str(snapshot), "files": files,
        "source_sha256": object_sha(files),
        "built_at_utc": "2026-10-14T00:00:00Z",
        "synthetic_fixture": True})
    run_root = root / "run_attempt"
    run_root.mkdir(parents=True)
    test_manifest_sha = manifest_entry["sha256"] if mode == "official" else None
    snapshot_source_sha = sha256_file(source_path) and _binding_source_sha(source_path)
    review_path = None
    if mode == "official":
        review_path = write_json(root / "local_platform_acceptance_20261014.json",
                                 dict(REVIEW_REQUIRED_FIELDS,
                                      **{"synthetic_fixture": True}))
    acceptance_sha = sha256_file(review_path) if review_path else None
    shared = {"plan_sha256": plan_sha,
              "package_logical_sha256": C1_COMBINED_LOGICAL_SHA,
              "combined_manifest_sha256": C1_COMBINED_MANIFEST_SHA,
              "source_sha256": snapshot_source_sha, "environment_sha256": env_sha,
              "acceptance_receipt_sha256": acceptance_sha,
              "entry_module": C1_ENTRY_MODULE, "python": REAL_INTERPRETER,
              "mode": document_mode, "test_manifest_sha256": test_manifest_sha}
    shard_digest_rows = []
    for index, size in enumerate(split):
        shard_dir = run_root / "chunks" / ("shard_%02d" % index)
        c1_dir = shard_dir / "c1"
        old_dir = c1_dir / "branch_V_official"
        ext_dir = c1_dir / "branch_V_external"
        rows = []
        for name in shards[index]["names"]:
            p_old, p_ext, c1, label = scores_for(int(name[4:-4]))
            rows.append({"file_name": name, "old_visual_score": repr(p_old),
                         "ext_visual_score": repr(p_ext), "c1_score": repr(c1),
                         "threshold": C1_THRESHOLD_REPR, "label": str(label)})
        write_csv(c1_dir / "predictions_20261011.csv", rows)
        submission_bytes = json.dumps({r["file_name"]: int(r["label"])
                                       for r in rows}, ensure_ascii=False) + "\n"
        (c1_dir / "submission_20261011.json").write_text(submission_bytes,
                                                         encoding="utf-8",
                                                         newline="")
        write_json(c1_dir / "run_receipt_20261011.json", {
            "pass": True, "candidate": "C1", "threshold": C1_THRESHOLD_REPR,
            "images": size,
            "submission_sha256": sha256_file(c1_dir / "submission_20261011.json"),
            "predictions_sha256": sha256_file(c1_dir / "predictions_20261011.csv"),
            "synthetic_fixture": True})
        branch_name = c1_dir / "branch_V_official"
        write_text(branch_name / "detailed_scores.csv",
                   "file_name,visual_score\n" + "".join(
                       "%s,%s\n" % (r["file_name"], r["old_visual_score"])
                       for r in rows))
        write_text(branch_name / "run_receipt.json", json.dumps(
            {"pack_sha256": "8d635cd4400ade37c3637e660cf74d1e9f29391e0413c93b2ce56c78bd8f354a",
             "synthetic_fixture": True}) + "\n")
        ext_name = c1_dir / "branch_V_external"
        write_text(ext_name / "predictions_20261009.csv",
                   "file_name,visual_score\n" + "".join(
                       "%s,%s\n" % (r["file_name"], r["ext_visual_score"])
                       for r in rows))
        write_text(ext_name / "predict_receipt_20261009.json", json.dumps(
            {"pack_sha256": "967e3296921a7f1cc2aac5eebc05011150b557edf5b3999a4c4fee86220f7207",
             "synthetic_fixture": True}) + "\n")
        write_text(shard_dir / "c1_run.log", "synthetic fixture log\n")
        write_json(shard_dir / "chunk_images_20261014.json",
                   shards[index]["paths"])
        images_list_sha = sha256_file(shard_dir / "chunk_images_20261014.json")
        receipt = {
            "scope": "competition_execution_20261014_shard", "state": "VERIFIED",
            "shard": "shard_%02d" % index, "index": index, "count": size,
            "names_sha256": shards[index]["names_sha256"],
            "candidate": "C1", "threshold_repr": C1_THRESHOLD_REPR,
            "artifacts": {
                "c1/predictions_20261011.csv":
                    sha256_file(c1_dir / "predictions_20261011.csv"),
                "c1/submission_20261011.json":
                    sha256_file(c1_dir / "submission_20261011.json"),
                "c1/run_receipt_20261011.json":
                    sha256_file(c1_dir / "run_receipt_20261011.json"),
                "c1/branch_V_official/detailed_scores.csv":
                    sha256_file(branch_name / "detailed_scores.csv"),
                "c1/branch_V_official/run_receipt.json":
                    sha256_file(branch_name / "run_receipt.json"),
                "c1/branch_V_external/predictions_20261009.csv":
                    sha256_file(ext_name / "predictions_20261009.csv"),
                "c1/branch_V_external/predict_receipt_20261009.json":
                    sha256_file(ext_name / "predict_receipt_20261009.json"),
                "c1_run.log": sha256_file(shard_dir / "c1_run.log"),
                "chunk_images_20261014.json": images_list_sha,
            },
            "inputs": {"images_list_sha256": images_list_sha, "count": size},
            "branch_runtime_lock": {"V_official": None, "V_external": {}},
            "c1_result": {"labels_positive": sum(int(r["label"]) for r in rows),
                          "timings": {}, "peak_vram_mib": {}},
            "verified_at_utc": "2026-10-14T00:00:01Z",
            "plan_sha256": plan_sha,
            "package_logical_sha256": shared["package_logical_sha256"],
            "combined_manifest_sha256": shared["combined_manifest_sha256"],
            "source_sha256": shared["source_sha256"],
            "environment_sha256": shared["environment_sha256"],
            "acceptance_receipt_sha256": acceptance_sha,
            "entry_module": C1_ENTRY_MODULE, "python": REAL_INTERPRETER,
            "mode": document_mode, "seconds": 0.0, "entry": "run",
            "started_at_utc": "2026-10-14T00:00:00Z", "synthetic_fixture": True,
        }
        write_json(shard_dir / "shard_receipt_20261014.json", receipt)
        state = {
            "schema_version": 1,
            "scope": "competition_execution_20261014_shard",
            "state": "VERIFIED", "shard": "shard_%02d" % index, "index": index,
            "count": size, "started_at_utc": "2026-10-14T00:00:00Z",
            "pid": 4242 + index, "owner": "synthetic",
            "plan_sha256": plan_sha,
            "images_list_sha256": images_list_sha,
            "names_sha256": shards[index]["names_sha256"],
            "package_logical_sha256": shared["package_logical_sha256"],
            "combined_manifest_sha256": shared["combined_manifest_sha256"],
            "source_sha256": shared["source_sha256"],
            "environment_sha256": shared["environment_sha256"],
            "acceptance_receipt_sha256": acceptance_sha,
            "entry_module": C1_ENTRY_MODULE, "python": REAL_INTERPRETER,
            "mode": document_mode, "test_manifest_sha256": test_manifest_sha,
            "finished_at_utc": "2026-10-14T00:00:01Z", "seconds": 0.0,
            "receipt": "shard_receipt_20261014.json",
            "receipt_sha256": sha256_file(shard_dir / "shard_receipt_20261014.json"),
            "synthetic_fixture": True,
        }
        write_json(shard_dir / "chunk_state.json", state)
        shard_digest_rows.append({
            "shard": "shard_%02d" % index, "count": size,
            "receipt_sha256": state["receipt_sha256"],
            "state_sha256": sha256_file(shard_dir / "chunk_state.json"),
            "shard_predictions_sha256":
                sha256_file(c1_dir / "predictions_20261011.csv")})
    write_json(run_root / "run_manifest_20261014.json", {
        "schema_version": 1, "scope": "competition_execution_20261014_run",
        "stage": "run", "created_at_utc": "2026-10-14T00:00:00Z",
        "owner": "synthetic", "pid": 4242, "run_root": str(run_root),
        "bindings": {k: v for k, v in shared.items()},
        "lock_sha256": format(4242, "064x"),
        "environment_receipt_sha256": env_sha, "synthetic_fixture": True})
    merged_dir = root / "merged"
    merged_dir.mkdir(parents=True)
    merged_rows = []
    for index in range(len(split)):
        with (run_root / "chunks" / ("shard_%02d" % index) / "c1" /
              "predictions_20261011.csv").open("r", encoding="utf-8",
                                               newline="") as handle:
            merged_rows.extend(list(csv.DictReader(handle)))
    merged_rows.sort(key=lambda row: row["file_name"])
    write_csv(merged_dir / "predictions_20261014.csv", merged_rows)
    (merged_dir / "submission_20261014.json").write_text(
        json.dumps({r["file_name"]: int(r["label"]) for r in merged_rows},
                   ensure_ascii=False) + "\n", encoding="utf-8", newline="")
    merged_bindings = {k: v for k, v in shared.items()
                       if k not in ("mode", "test_manifest_sha256")}
    write_json(merged_dir / "merged_run_receipt_20261014.json", {
        "schema_version": 1, "scope": "competition_execution_20261014_merged",
        "created_at_utc": "2026-10-14T00:00:02Z", "candidate": "C1",
        "threshold_repr": C1_THRESHOLD_REPR,
        "formula": "c1_score = (float(p_old) + float(p_ext)) / 2.0",
        "mode": document_mode, "images": len(merged_rows),
        "labels_positive": sum(int(r["label"]) for r in merged_rows),
        "plan_sha256": plan_sha, "names_sha256": object_sha(sorted(ordered)),
        "run_root": str(run_root),
        "run_manifest_sha256": sha256_file(run_root / "run_manifest_20261014.json"),
        "bindings": merged_bindings,
        "shards": shard_digest_rows,
        "artifacts": {"predictions_20261014.csv":
                      sha256_file(merged_dir / "predictions_20261014.csv"),
                      "submission_20261014.json":
                      sha256_file(merged_dir / "submission_20261014.json")},
        "formal_test_inference_started": mode == "official",
        "synthetic_fixture": True})
    return {"root": root, "plan": plan_path, "plan_sha": plan_sha,
            "run_manifest": run_root / "run_manifest_20261014.json",
            "environment": env_path, "source_binding": source_path,
            "merged": merged_dir, "manifest": manifest_path,
            "manifest_csv": manifest_csv, "review": review_path,
            "acceptance_sha": acceptance_sha,
            "shards": [(i, run_root / "chunks" / ("shard_%02d" % i))
                       for i in range(len(split))]}


def _binding_source_sha(path):
    import json
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    return document.get("source_sha256")

def json_mutator(field, value):
    def apply(target):
        document = json.loads(Path(target).read_text(encoding="utf-8"))
        holder = document
        if "." in field:
            parts = field.split(".")
            holder = document
            for part in parts[:-1]:
                holder = holder[part]
            holder[parts[-1]] = value
        else:
            document[field] = value
        Path(target).write_text(json.dumps(document, ensure_ascii=False, indent=2)
                                + "\n", encoding="utf-8", newline="")
    return apply


def delete_file(_unused=None):
    def apply(target):
        Path(target).unlink()
    return apply


def branch_score_drift_mutator():
    def apply(target):
        lines = Path(target).read_text(encoding="utf-8").splitlines(True)
        fields = lines[1].split(",")
        fields[1] = repr(float(fields[1]) + 1e-9)
        lines[1] = ",".join(fields)
        Path(target).write_text("".join(lines), encoding="utf-8", newline="")
    return apply


def run_final(tree, mode, out, chunk_args=None, skip_review=False,
              extra_flags=None, manifest_override=None):
    command = [PYTHON, "-m",
               "scripts.competition_acceptance_20261014.acceptance_runner_20261014",
               "final",
               "--merged-dir", str(tree["merged"]),
               "--chunk-plan", str(tree["plan"]),
               "--mode", mode,
               "--run-manifest", str(tree["run_manifest"]),
               "--environment", str(tree["environment"]),
               "--source-binding", str(tree["source_binding"]),
               "--project-root", str(PROJECT_ROOT),
               "--package", C1_PACKAGE,
               "--out", str(out)]
    if mode == "official":
        command += ["--manifest", str(manifest_override or tree["manifest"]),
                    "--manifest-csv", str(tree["manifest_csv"]),
                    "--package", C1_PACKAGE]
        if not skip_review:
            command += ["--review-receipt", str(tree["review"])]
    for shard_id, path in (chunk_args if chunk_args is not None else tree["shards"]):
        command += ["--chunk", "%d=%s" % (shard_id, path)]
    if extra_flags:
        command += extra_flags
    if out.exists():
        out.unlink()
    return subprocess.run(command, capture_output=True, text=True, timeout=3600,
                          cwd=str(PROJECT_ROOT))


def part_a_real_artifacts():
    findings = []
    p31 = load_a_plan(A_ROOT / "chunk_plan_31_20261014.json",
                      expect_count=31, expect_shard_count=2)
    findings.append({"informational": True, "case": "PART_A_plan31_read", "expected_pass": True,
                     "pass": True, "detail": "split=%s" % (p31["split"],)})
    p53 = load_a_plan(A_ROOT / "chunk_plan_20261014.json",
                      expect_count=5313, expect_shard_count=11)
    findings.append({"informational": True, "case": "PART_A_plan5313_read", "expected_pass": True,
                     "pass": True, "detail": "shards=%d" % len(p53["shards"])})
    p21 = load_a_plan(ATTEMPT2 / "plan21.json")
    shard_pass = 0
    for index in range(len(p21["shards"])):
        bundle = load_a_shard_bundle(ATTEMPT2 / "run21" / "chunks" /
                                     ("shard_%02d" % index), p21, index)
        if bundle["state"].get("state") == "VERIFIED":
            shard_pass += 1
    findings.append({"informational": True, "case": "PART_A_attempt2_shards_11_bundle",
                     "expected_pass": True, "pass": shard_pass == 11,
                     "detail": "verified_shards=%d" % shard_pass})
    strict_ok = False
    try:
        load_a_merged_receipt(ATTEMPT2 / "merge3", ATTEMPT2 / "plan21.json", p21,
                              expect_mode="engineering", pending_a05_ok=False)
        strict_ok = True
    except AcceptanceFailure as exc:
        findings.append({"informational": True, "case": "PART_A_merge3_strict_pending_a05",
                         "expected_pass": False, "pass": True,
                         "detail": str(exc)[:200]})
    if strict_ok:
        findings.append({"informational": True, "case": "PART_A_merge3_strict_pending_a05",
                         "expected_pass": True,
                         "pass": False,
                         "detail": "A-05 field unexpectedly accepted"})
    merged = load_a_merged_receipt(ATTEMPT2 / "merge3", ATTEMPT2 / "plan21.json",
                                   p21, expect_mode="engineering",
                                   pending_a05_ok=True)
    findings.append({"informational": True, "case": "PART_A_merge3_interface_fields",
                     "expected_pass": True,
                     "pass": len(merged["pending"]) == 1
                     and merged["pending"][0]["pending"] ==
                     "A-05_formal_test_inference_started",
                     "detail": "pending=%s" % (merged["pending"],)})
    return findings


def main():
    import tempfile

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []

    def log(name, expected_pass, completed):
        summary.append({"case": name, "expected_pass": expected_pass,
                        "pass": completed.returncode == 0,
                        "exit": completed.returncode,
                        "stdout": completed.stdout.strip()[-260:],
                        "stderr": completed.stderr.strip()[-260:]})

    summary.extend(part_a_real_artifacts())

    with tempfile.TemporaryDirectory(prefix="d_ad01_joint_") as tmp:
        tmp_root = Path(tmp)
        templates = {}
        for mode in ("engineering", "official"):
            templates[mode] = build_tree(tmp_root / ("template_" + mode), mode)
        log("engineering_clean", True, run_final(
            templates["engineering"], "engineering",
            RESULT_DIR / "engineering_clean.json"))
        log("official_clean", True, run_final(
            templates["official"], "official", RESULT_DIR / "official_clean.json"))

        eng = templates["engineering"]
        s0, s1 = eng["shards"]
        cli_cases = [
            ("engineering_dup_shard_id",
             dict(chunk_args=[(0, s0[1]), (0, s1[1])])),
            ("engineering_missing_shard", dict(chunk_args=[(0, s0[1])])),
            ("engineering_dup_shard_dir",
             dict(chunk_args=[(0, s0[1]), (1, s0[1])])),
            ("engineering_negative_id",
             dict(chunk_args=[(-1, s0[1]), (1, s1[1])])),
            ("engineering_out_of_range_id",
             dict(chunk_args=[(0, s0[1]), (2, s1[1])])),
        ]
        for name, spec in cli_cases:
            log(name, False,
                run_final(eng, "engineering", RESULT_DIR / (name + ".json"),
                          **spec))

        shard0_state = "run_attempt/chunks/shard_00/chunk_state.json"
        shard0_receipt = "run_attempt/chunks/shard_00/shard_receipt_20261014.json"
        shard0_branch = ("run_attempt/chunks/shard_00/c1/branch_V_official/"
                         "detailed_scores.csv")
        shard1_ext_receipt = ("run_attempt/chunks/shard_01/c1/branch_V_external/"
                              "predict_receipt_20261009.json")
        merged_receipt = "merged/merged_run_receipt_20261014.json"

        tree_cases = [
            ("engineering_non_verified_state", "engineering",
             {shard0_state: json_mutator("state", "RUNNING")}, None),
            ("engineering_state_receipt_drift", "engineering",
             {shard0_state: json_mutator("receipt_sha256", "0" * 64)}, None),
            ("engineering_receipt_candidate_drift", "engineering",
             {shard0_receipt: json_mutator("candidate", "C2")}, None),
            ("engineering_missing_branch_raw_csv", "engineering",
             {shard0_branch: delete_file()}, None),
            ("engineering_missing_branch_receipt", "engineering",
             {shard1_ext_receipt: delete_file()}, None),
            ("engineering_branch_score_drift", "engineering",
             {shard0_branch: branch_score_drift_mutator()}, None),
            ("engineering_environment_drift", "engineering",
             {"environment_20261014.json":
              json_mutator("environment_sha256", "0" * 64)}, None),
            ("engineering_source_binding_drift", "engineering",
             {"source_binding_20261014.json":
              json_mutator("source_sha256", "0" * 64)}, None),
            ("engineering_merged_plan_sha_drift", "engineering",
             {merged_receipt: json_mutator("plan_sha256", "0" * 64)}, None),
            ("engineering_entry_drift", "engineering",
             {merged_receipt: json_mutator("bindings.entry_module",
                                           "c2.fake.entry")}, None),
            ("engineering_merged_positive_drift", "engineering",
             {merged_receipt: json_mutator("labels_positive", 999999)}, None),
            ("official_missing_review", "official", {},
             {"skip_review": True}),
            ("official_bad_review_field", "official",
             {"local_platform_acceptance_20261014.json":
              json_mutator("review_decision", "SOMETHING_ELSE")}, None),
            ("official_review_sha_drift", "official",
             {merged_receipt:
              json_mutator("bindings.acceptance_receipt_sha256", "0" * 64)}, None),
            ("official_formal_flag_off", "official",
             {merged_receipt:
              json_mutator("formal_test_inference_started", False)}, None),
            ("official_fake_entry", "official",
             {merged_receipt:
              json_mutator("bindings.entry_module", "fake.entry")}, None),
        ]
        for name, mode, mutations, run_kwargs in tree_cases:
            tree = build_tree(tmp_root / ("case_" + name), mode)
            for relative, mutator in mutations.items():
                mutator(tree["root"] / relative)
            log(name, False,
                run_final(tree, mode, RESULT_DIR / (name + ".json"),
                          **(run_kwargs or {})))

        engineering_tree = build_tree(tmp_root / "case_fixture_as_official",
                                      "engineering")
        log("official_real_fixture_tree_rejected", False, run_final(
            engineering_tree, "official", RESULT_DIR /
            "official_real_fixture_tree_rejected.json"))
        shutil.rmtree(tmp_root / "case_fixture_as_official", ignore_errors=True)

    informational = [c for c in summary if c.get("informational")]
    scored = [c for c in summary if not c.get("informational")]
    positive_ok = [c for c in scored if c.get("expected_pass") is True
                   and c.get("pass") is True]
    negative_ok = [c for c in scored if c.get("expected_pass") is False
                   and c.get("pass") is False]
    problems = [c for c in scored
                if (c.get("expected_pass"), c.get("pass")) not in
                ((True, True), (False, False))]
    (RESULT_DIR / "summary_20261014.json").write_text(
        json.dumps({"scope": "competition_acceptance_20261014.ad01_joint",
                    "cases": summary,
                    "counts": {"positive_ok": len(positive_ok),
                               "negative_ok": len(negative_ok),
                               "problems": len(problems)}},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for case in problems:
        print("PROBLEM", case.get("case"), case.get("exit"),
              (case.get("stderr") or "")[:220])
    print(json.dumps({"counts": {"positive_ok": len(positive_ok),
                                 "negative_ok": len(negative_ok),
                                 "problems": len(problems)}}))


if __name__ == "__main__":
    main()
