"""D正式验收补强电池（attempt2，D-F1~D-F4）：R《修订复审§3》四项缺口的必拒负例、
真正的fixture正例、A真实桥产物复用检查。全部CPU子进程；不覆盖attempt1任何回执。

正例（--fixture 显式合成通道）：engineering_clean_fixture / official_clean_fixture /
bridge31_reuse_fixture / bridge5313_reuse_fixture（R attempt2 真实A桥产物复用）。
负例：official遗留误接受路径（无fixture被拒）、计划↔清单成员比对、合并成员完整性、
R签署件pass/阈值/许可字段严格类型与绑定逐项相等、接受绑定非空、合并→run manifest文件SHA、
run manifest→环境文件SHA、合并片摘要→state/回执/片CSV SHA、合并pass严格true、
分支回执候选/pass/冻结包/V_external双TF32锁、工程16+15/正式512×10+193必须实际成员成立、
bridge5313冒充official被拒（复现R记录的initial_driver_failure）。
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path("C:/Users/34756/Desktop/人工智能挑战赛").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.competition_acceptance_20261014.a_schema_20261014 import (  # noqa: E402
    C1_ENTRY_MODULE,
    AcceptanceFailure,
    load_a_plan,
    object_sha,
)
from scripts.competition_acceptance_20261014.acceptance_core_20261014 import (  # noqa: E402
    C1_COMBINED_LOGICAL_SHA,
    C1_COMBINED_MANIFEST_SHA,
    C1_THRESHOLD,
    C1_THRESHOLD_REPR,
    OFFICIAL_MANIFEST_SHA,
    sha256_file,
)

PYTHON = sys.executable
R_REVIEW = Path("F:/AI/fire_project/runs/competition_day_20261014/R_review/"
                "engineering_AD_C_review_attempt2_20261014")
BRIDGE31 = R_REVIEW / "actual_A_cpu_bridge_31_20261014"
BRIDGE5313 = R_REVIEW / "actual_A_cpu_bridge_5313_20261014"
C1_PACKAGE = ("F:/AI/fire_project/dist/c1_combined_delivery_20261011/"
              "package_attempt3/c1_combined_20261011")
FROZEN_MANIFEST = "F:/AI/fire_project/runs/official_test_release_20261014/" \
                  "attempt1_20261014/test_manifest_20261014.json"
FROZEN_MANIFEST_CSV = "F:/AI/fire_project/runs/official_test_release_20261014/" \
                      "attempt1_20261014/test_manifest_20261014.csv"
RESULT_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "F:/AI/fire_project/runs/competition_day_20261014/"
    "D_acceptance/attempt2_20261014/df_fixes_joint_20261014")

REAL_INTERPRETER = "F:/AI/fire_yolo/Scripts/python.exe"
DETAIL_COLUMNS = ["file_name", "old_visual_score", "ext_visual_score", "c1_score",
                  "threshold", "label"]
DELETE = object()


def scores_for(i):
    p_old = (0.010 * (i % 97 + 1)) % 1.0
    p_ext = (0.017 * (i % 89 + 1)) % 1.0
    c1 = (p_old + p_ext) / 2.0
    return p_old, p_ext, c1, int(c1 >= C1_THRESHOLD)


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="")
    return path


def write_csv(path, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=DETAIL_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(buffer.getvalue(), encoding="utf-8", newline="")
    return path


def build_tree(root, mode):
    """A-format synthetic tree (fixture-scope): engineering=31/16+15, official=5313.

    D-F2 compliant: R receipt carries pass/strict fields/bindings and is written
    BEFORE the run manifest so acceptance_receipt_sha256 binds everywhere.
    """
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    count = 31 if mode == "engineering" else 5313
    split = [16, 15] if mode == "engineering" else [512] * 10 + [193]
    document_mode = "formal" if mode == "official" else "engineering"
    names = ["syn_%05d.jpg" % i for i in range(count)]
    entry = {"module": C1_ENTRY_MODULE, "package": C1_PACKAGE, "candidate": "C1",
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
            "threshold": C1_THRESHOLD,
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
                       "members": members, "members_sha256": object_sha(members),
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
    target = snapshot / "competition_execution_20261014"
    target.mkdir(parents=True, exist_ok=True)
    src_dir = PROJECT_ROOT / "scripts" / "competition_execution_20261014"
    for member in sorted(src_dir.rglob("*.py")):
        relative = member.relative_to(src_dir)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(member, destination)
    files = {}
    for path in sorted(target.rglob("*.py")):
        files[path.relative_to(snapshot).as_posix()] = sha256_file(path)
    source_document = {"root": str(snapshot), "files": files,
                       "source_sha256": object_sha(files),
                       "built_at_utc": "2026-10-14T00:00:00Z",
                       "synthetic_fixture": True}
    source_path = write_json(root / "source_binding_20261014.json", source_document)
    snapshot_source_sha = source_document["source_sha256"]

    review_path = None
    if mode == "official":
        review_path = write_json(root / "local_platform_acceptance_20261014.json", {
            "pass": True, "candidate": "C1", "threshold": C1_THRESHOLD,
            "anchor_images": 31, "anchor_label_changes": 0,
            "review_decision": "ACCEPT_FOR_OFFICIAL_INFERENCE",
            "allow_formal_test_inference": True, "allow_training": False,
            "allow_cloud_paid_execution": False, "allow_platform_submission": False,
            "formal_R1_issued": True,
            "bindings": {
                "A_source_sha256": snapshot_source_sha,
                "test_manifest_sha256": manifest_entry["sha256"],
                "combined_manifest_sha256": C1_COMBINED_MANIFEST_SHA,
                "combined_pack_sha256": C1_COMBINED_LOGICAL_SHA,
                "formal_plan_sha256": plan_sha,
                "environment_object_sha256": env_sha,
                "anchor31_receipt_sha256": "e" * 64,
                "d_engineering_receipt_sha256": "f" * 64},
            "synthetic_fixture": True})
    acceptance_sha = sha256_file(review_path) if review_path else None
    test_manifest_sha = manifest_entry["sha256"]
    shared = {"plan_sha256": plan_sha,
              "package_logical_sha256": C1_COMBINED_LOGICAL_SHA,
              "combined_manifest_sha256": C1_COMBINED_MANIFEST_SHA,
              "source_sha256": snapshot_source_sha, "environment_sha256": env_sha,
              "acceptance_receipt_sha256": acceptance_sha,
              "entry_module": C1_ENTRY_MODULE, "python": REAL_INTERPRETER,
              "mode": document_mode, "test_manifest_sha256": test_manifest_sha}
    shard_digest_rows = []
    for index, size in enumerate(split):
        shard_dir = root / "run_attempt" / "chunks" / ("shard_%02d" % index)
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
        (c1_dir / "submission_20261011.json").write_text(
            json.dumps({r["file_name"]: int(r["label"]) for r in rows},
                       ensure_ascii=False) + "\n", encoding="utf-8", newline="")
        write_json(c1_dir / "run_receipt_20261011.json", {
            "pass": True, "candidate": "C1", "threshold": C1_THRESHOLD_REPR,
            "images": size,
            "submission_sha256": sha256_file(c1_dir / "submission_20261011.json"),
            "predictions_sha256": sha256_file(c1_dir / "predictions_20261011.csv"),
            "synthetic_fixture": True})
        write_text = write_json
        branch_old_csv = c1_dir / "branch_V_official" / "detailed_scores.csv"
        branch_old_csv.parent.mkdir(parents=True, exist_ok=True)
        branch_old_csv.write_text(
            "file_name,visual_score\n" + "".join(
                "%s,%s\n" % (r["file_name"], r["old_visual_score"]) for r in rows),
            encoding="utf-8", newline="")
        write_json(c1_dir / "branch_V_official" / "run_receipt.json", {
            "candidate": "V_official", "pass": True, "n_images": size,
            "pack_sha256": "aaaaaaaa" * 8, "runtime_recorded": False,
            "synthetic_fixture": True})
        branch_ext_csv = c1_dir / "branch_V_external" / "predictions_20261009.csv"
        branch_ext_csv.parent.mkdir(parents=True, exist_ok=True)
        branch_ext_csv.write_text(
            "file_name,visual_score\n" + "".join(
                "%s,%s\n" % (r["file_name"], r["ext_visual_score"]) for r in rows),
            encoding="utf-8", newline="")
        write_json(c1_dir / "branch_V_external" / "predict_receipt_20261009.json", {
            "candidate": "V_external", "pass": True, "images": size,
            "pack_sha256": "bbbbbbbb" * 8,
            "runtime_lock": {"attention": "eager", "bf16_supported": True,
                             "cuda": "12.8", "cudnn_tf32": False,
                             "eval_mode": True, "matmul_tf32": False,
                             "python": "3.11.0", "torch": "2.11.0+cu128",
                             "transformers": "4.57.6"},
            "synthetic_fixture": True})
        (shard_dir / "c1_run.log").write_text("synthetic fixture log\n",
                                              encoding="utf-8", newline="")
        write_json(shard_dir / "chunk_images_20261014.json", shards[index]["paths"])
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
                    sha256_file(branch_old_csv),
                "c1/branch_V_official/run_receipt.json":
                    sha256_file(c1_dir / "branch_V_official" / "run_receipt.json"),
                "c1/branch_V_external/predictions_20261009.csv":
                    sha256_file(branch_ext_csv),
                "c1/branch_V_external/predict_receipt_20261009.json":
                    sha256_file(c1_dir / "branch_V_external"
                                / "predict_receipt_20261009.json"),
                "c1_run.log": sha256_file(shard_dir / "c1_run.log"),
                "chunk_images_20261014.json": images_list_sha},
            "inputs": {"images_list_sha256": images_list_sha, "count": size},
            "branch_runtime_lock": {"V_official": None,
                                    "V_external": {"matmul_tf32": False,
                                                   "cudnn_tf32": False,
                                                   "eval_mode": True}},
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
            "started_at_utc": "2026-10-14T00:00:00Z", "synthetic_fixture": True}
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
            "synthetic_fixture": True}
        write_json(shard_dir / "chunk_state.json", state)
        shard_digest_rows.append({
            "shard": "shard_%02d" % index, "count": size,
            "receipt_sha256": state["receipt_sha256"],
            "state_sha256": sha256_file(shard_dir / "chunk_state.json"),
            "shard_predictions_sha256":
                sha256_file(c1_dir / "predictions_20261011.csv")})
    run_manifest_path = root / "run_attempt" / "run_manifest_20261014.json"
    write_json(run_manifest_path, {
        "schema_version": 1, "scope": "competition_execution_20261014_run",
        "stage": "run", "created_at_utc": "2026-10-14T00:00:00Z",
        "owner": "synthetic", "pid": 4242, "run_root": str(root / "run_attempt"),
        "bindings": dict(shared), "lock_sha256": format(4242, "064x"),
        "environment_receipt_sha256": sha256_file(env_path),
        "source_binding": {"files": files, "source_sha256": snapshot_source_sha},
        "synthetic_fixture": True})
    merged_dir = root / "merged"
    merged_dir.mkdir(parents=True)
    merged_rows = []
    for index in range(len(split)):
        with (root / "run_attempt" / "chunks" / ("shard_%02d" % index) / "c1" /
              "predictions_20261011.csv").open("r", encoding="utf-8",
                                               newline="") as handle:
            merged_rows.extend(list(csv.DictReader(handle)))
    merged_rows.sort(key=lambda row: row["file_name"])
    merged_csv = write_csv(merged_dir / "predictions_20261014.csv", merged_rows)
    (merged_dir / "submission_20261014.json").write_text(
        json.dumps({r["file_name"]: int(r["label"]) for r in merged_rows},
                   ensure_ascii=False) + "\n", encoding="utf-8", newline="")
    merged_bindings = {k: v for k, v in shared.items()
                       if k not in ("mode", "test_manifest_sha256")}
    merged_receipt = {
        "schema_version": 1, "scope": "competition_execution_20261014_merged",
        "created_at_utc": "2026-10-14T00:00:02Z", "pass": True,
        "candidate": "C1", "threshold_repr": C1_THRESHOLD_REPR,
        "formula": "c1_score = (float(p_old) + float(p_ext)) / 2.0",
        "mode": document_mode, "images": len(merged_rows),
        "labels_positive": sum(int(r["label"]) for r in merged_rows),
        "plan_sha256": plan_sha, "names_sha256": object_sha(sorted(ordered)),
        "run_root": str(root / "run_attempt"),
        "run_manifest_sha256": sha256_file(run_manifest_path),
        "bindings": merged_bindings,
        "shards": shard_digest_rows,
        "artifacts": {"predictions_20261014.csv": sha256_file(merged_csv),
                      "submission_20261014.json":
                          sha256_file(merged_dir / "submission_20261014.json")},
        "formal_test_inference_started": mode == "official",
        "synthetic_fixture": True}
    write_json(merged_dir / "merged_run_receipt_20261014.json", merged_receipt)
    return {"root": root, "plan": plan_path, "plan_sha": plan_sha,
            "run_manifest": run_manifest_path, "environment": env_path,
            "source_binding": source_path, "merged": merged_dir,
            "manifest": manifest_path, "manifest_csv": manifest_csv,
            "review": review_path, "acceptance_sha": acceptance_sha,
            "environment_sha": env_sha, "source_sha": snapshot_source_sha,
            "shards": [(i, root / "run_attempt" / "chunks" / ("shard_%02d" % i))
                       for i in range(len(split))]}


def json_mutator(field, value):
    DELETE_MARK = DELETE

    def apply(target):
        document = json.loads(Path(target).read_text(encoding="utf-8"))

        def descend(holder, part):
            if isinstance(holder, list) and part.isdigit():
                return holder[int(part)]
            return holder[part]

        holder = document
        if "." in field:
            parts = field.split(".")
            for part in parts[:-1]:
                holder = descend(holder, part)
            if value is DELETE_MARK:
                if isinstance(holder, list) and parts[-1].isdigit():
                    holder.pop(int(parts[-1]))
                else:
                    holder.pop(parts[-1], None)
            elif isinstance(holder, list) and parts[-1].isdigit():
                holder[int(parts[-1])] = value
            else:
                holder[parts[-1]] = value
        elif value is DELETE_MARK:
            document.pop(field, None)
        else:
            document[field] = value
        Path(target).write_text(json.dumps(document, ensure_ascii=False, indent=2)
                                + "\n", encoding="utf-8", newline="")
    return apply


def merged_membership_shrink_mutator():
    """Drop the last merged row but keep every recorded sha/label consistent,
    so only the plan/manifest member-equality chain can reject it."""

    def apply(root):
        merged = Path(root) / "merged"
        csv_path = merged / "predictions_20261014.csv"
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows = rows[:-1]
        write_csv(csv_path, rows)
        (merged / "submission_20261014.json").write_text(
            json.dumps({r["file_name"]: int(r["label"]) for r in rows},
                       ensure_ascii=False) + "\n", encoding="utf-8", newline="")
        receipt_path = merged / "merged_run_receipt_20261014.json"
        document = json.loads(receipt_path.read_text(encoding="utf-8"))
        names = sorted(row["file_name"] for row in rows)
        document["images"] = len(rows)
        document["labels_positive"] = sum(int(r["label"]) for r in rows)
        document["names_sha256"] = object_sha(names)
        document["artifacts"]["predictions_20261014.csv"] = sha256_file(csv_path)
        document["artifacts"]["submission_20261014.json"] = sha256_file(
            merged / "submission_20261014.json")
        receipt_path.write_text(json.dumps(document, ensure_ascii=False, indent=2)
                                + "\n", encoding="utf-8", newline="")
    return apply


def repair_plan_digests(document):
    """Recompute all plan digests after member mutation (keeps the fault only
    inside the field under test)."""
    for shard in document["shards"]:
        shard["names_sha256"] = object_sha(shard["names"])
        shard["members_sha256"] = object_sha(shard["members"])
    ordered = [n for s in document["shards"] for n in s["names"]]
    all_paths = [p for s in document["shards"] for p in s["paths"]]
    document["names_sha256"] = object_sha(ordered)
    document["paths_sha256"] = object_sha(all_paths)
    document["expect_count"] = sum(s["count"] for s in document["shards"])


def mutated_plan(plan_path, mutate):
    document = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    mutate(document)
    repair_plan_digests(document)
    destination = Path(plan_path).with_name("mutated_plan.json")
    destination.write_text(json.dumps(document, ensure_ascii=False, indent=2)
                           + "\n", encoding="utf-8", newline="")
    return destination


def run_final(tree, mode, out, chunk_args=None, extra_flags=None,
              manifest_override=None, manifest_csv_override=None):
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
        command += ["--manifest",
                    str(manifest_override or tree.get("manifest") or FROZEN_MANIFEST),
                    "--manifest-csv",
                    str(manifest_csv_override or tree.get("manifest_csv")
                        or FROZEN_MANIFEST_CSV)]
        if tree.get("review"):
            command += ["--review-receipt", str(tree["review"])]
    chunk_list = chunk_args if chunk_args is not None else sorted(
        tree["shards"], key=lambda item: item[0])
    for shard_id, path in chunk_list:
        command += ["--chunk", "%d=%s" % (shard_id, path)]
    if extra_flags:
        command += extra_flags
    if out.exists():
        out.unlink()
    return subprocess.run(command, capture_output=True, text=True, timeout=3600,
                          cwd=str(PROJECT_ROOT))


def bridge_tree(root_dir, source_binding_path=None):
    """A's real bridge products carry an inline source binding without a root
    path; D rebinds it against A's actual frozen code directory for re-hashing."""
    if source_binding_path is None:
        source_binding_path = root_dir / ".." / "extracted_source_binding_20261014.json"
    manifest_document = json.loads(
        (root_dir / "run" / "run_manifest_20261014.json").read_text(encoding="utf-8"))
    inline = manifest_document.get("source_binding")
    if inline:
        document = dict(inline)
        document["root"] = str(PROJECT_ROOT / "scripts" /
                               "competition_execution_20261014")
        write_json(source_binding_path, document)
    else:
        source_binding_path = root_dir / "source_binding_20261014.json"
    return {"merged": root_dir / "merged",
            "plan": root_dir / "plan_20261014.json",
            "run_manifest": root_dir / "run" / "run_manifest_20261014.json",
            "environment": root_dir / "run" / "environment_20261014.json",
            "source_binding": source_binding_path,
            "manifest": None, "manifest_csv": None, "review": None,
            "shards": [(int(path.name.split("_")[1]),
                        path) for path in
                       sorted((root_dir / "run" / "chunks").iterdir())]}


def main():
    summary = []
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    def log_cli(name, expected_pass, completed):
        summary.append({"case": name, "expected_pass": expected_pass,
                        "pass": completed.returncode == 0,
                        "exit": completed.returncode,
                        "stdout": completed.stdout.strip()[-240:],
                        "stderr": completed.stderr.strip()[-240:]})

    tmp_root = Path(tempfile.mkdtemp(prefix="d_df_fixes_"))
    try:
        engineering = build_tree(tmp_root / "template_engineering", "engineering")
        official = build_tree(tmp_root / "template_official", "official")

        log_cli("positive_engineering_clean_fixture", True, run_final(
            engineering, "engineering", RESULT_DIR /
            "positive_engineering_clean_fixture.json",
            extra_flags=["--fixture"]))
        log_cli("positive_official_clean_fixture", True, run_final(
            official, "official", RESULT_DIR /
            "positive_official_clean_fixture.json", extra_flags=["--fixture"]))
        bridge31_tree = bridge_tree(BRIDGE31)
        log_cli("positive_bridge31_reuse_fixture", True, run_final(
            bridge31_tree, "engineering",
            RESULT_DIR / "positive_bridge31_reuse_fixture.json",
            extra_flags=["--fixture"]))
        # The 11-shard 5313 bridge is a reader-level interface product: R's own
        # consumption was reader-level; the official CLI branch stays pinned to
        # the formal 5313 plan (see df4_bridge5313_as_official_rejected).
        reused = {"shards": 0, "merged": False, "run_manifest": False}
        try:
            p53 = load_a_plan(BRIDGE5313 / "plan_20261014.json",
                              expect_count=5313, expect_shard_count=11)
            from scripts.competition_acceptance_20261014.a_schema_20261014 import (
                load_a_merged_receipt, load_a_run_manifest, load_a_shard_bundle,
                verify_a_source_binding, check_a_environment)
            merged_53 = load_a_merged_receipt(
                BRIDGE5313 / "merged", BRIDGE5313 / "plan_20261014.json", p53,
                expect_mode="engineering")
            reuse_actuals = merged_53["bindings"]
            bridge53_manifest = load_a_run_manifest(
                BRIDGE5313 / "run" / "run_manifest_20261014.json",
                merged_53["receipt"],
                environment_path=BRIDGE5313 / "run" / "environment_20261014.json")
            verify_a_source_binding(
                bridge_tree(BRIDGE5313)["source_binding"], reuse_actuals)
            check_a_environment(BRIDGE5313 / "run" / "environment_20261014.json",
                                reuse_actuals)
            for index in range(11):
                load_a_shard_bundle(
                    BRIDGE5313 / "run" / "chunks" / ("shard_%02d" % index),
                    p53, index, expect_bindings=reuse_actuals)
            reused["shards"] = 11
            reused["merged"] = True
            reused["run_manifest"] = True
            summary.append({"case": "positive_bridge5313_reuse_readerlevel",
                            "expected_pass": True,
                            "pass": reused["shards"] == 11,
                            "detail": reused})
        except Exception as exc:  # noqa: BLE001
            summary.append({"case": "positive_bridge5313_reuse_readerlevel",
                            "expected_pass": True, "pass": False,
                            "detail": type(exc).__name__ + ": " + str(exc)[:200]})

        # D-F1: the legacy acceptance path must now be rejected without --fixture.
        log_cli("df1_official_clean_without_fixture_rejected", False, run_final(
            official, "official", RESULT_DIR / "df1_no_fixture_rejected.json"))
        log_cli("df1_plan_vs_frozen_manifest_mismatch", False, run_final(
            official, "official", RESULT_DIR / "df1_frozen_manifest_mismatch.json",
            manifest_override=FROZEN_MANIFEST,
            manifest_csv_override=FROZEN_MANIFEST_CSV))
        shrunk_tree = build_tree(tmp_root / "case_df1_shrink", "official")
        merged_membership_shrink_mutator()(shrunk_tree["root"])
        log_cli("df1_merged_member_missing_rejected", False, run_final(
            shrunk_tree, "official", RESULT_DIR /
            "df1_merged_member_missing.json", extra_flags=["--fixture"]))

        # D-F2: strict R1 field/binding semantics.
        review = "local_platform_acceptance_20261014.json"
        review_cases = [
            ("df2_review_pass_false", json_mutator("pass", False)),
            ("df2_review_threshold_drift", json_mutator("threshold", 0.0137)),
            ("df2_review_allow_training_true", json_mutator("allow_training", True)),
            ("df2_review_anchor_missing_binding",
             json_mutator("bindings.anchor31_receipt_sha256", DELETE)),
            ("df2_review_binding_value_drift",
             json_mutator("bindings.test_manifest_sha256", "a" * 64)),
        ]
        for name, mutator in review_cases:
            tree = build_tree(tmp_root / ("case_" + name), "official")
            mutator(tree["root"] / review)
            log_cli(name, False, run_final(
                tree, "official", RESULT_DIR / (name + ".json"),
                extra_flags=["--fixture"]))
        rebind_tree = build_tree(tmp_root / "case_df2_acceptance_null", "official")
        json_mutator("bindings.acceptance_receipt_sha256", None)(
            rebind_tree["merged"] / "merged_run_receipt_20261014.json")
        log_cli("df2_acceptance_binding_null_rejected", False, run_final(
            rebind_tree, "official", RESULT_DIR /
            "df2_acceptance_binding_null.json", extra_flags=["--fixture"]))

        # D-F3: recorded SHA references must equal real bytes; strict pass flag.
        merged_receipt_rel = "merged/merged_run_receipt_20261014.json"
        d3_cases = [
            ("df3_merged_run_manifest_sha_zero",
             json_mutator("run_manifest_sha256", "0" * 64), None),
            ("df3_merged_summary_state_sha_zero",
             json_mutator("shards.0.state_sha256", "0" * 64), None),
            ("df3_merged_summary_predictions_sha_zero",
             json_mutator("shards.0.shard_predictions_sha256", "0" * 64), None),
            ("df3_merged_pass_false", json_mutator("pass", False), None),
        ]
        for name, mutator, _ in d3_cases:
            tree = build_tree(tmp_root / ("case_" + name), "engineering")
            mutator(tree["root"] / merged_receipt_rel)
            log_cli(name, False, run_final(
                tree, "engineering", RESULT_DIR / (name + ".json"),
                extra_flags=["--fixture"]))
        env_tree = build_tree(tmp_root / "case_df3_env_sha", "engineering")
        json_mutator("environment_receipt_sha256", "0" * 64)(
            env_tree["run_manifest"])
        log_cli("df3_run_manifest_env_file_sha_zero", False, run_final(
            env_tree, "engineering", RESULT_DIR / "df3_env_sha_zero.json",
            extra_flags=["--fixture"]))
        branch_cases = [
            ("df3_branch_candidate_drift",
             "run_attempt/chunks/shard_00/c1/branch_V_external/"
             "predict_receipt_20261009.json",
             json_mutator("candidate", "V_externalx")),
            ("df3_branch_pass_false",
             "run_attempt/chunks/shard_01/c1/branch_V_official/run_receipt.json",
             json_mutator("pass", False)),
        ]
        for name, relative, mutator in branch_cases:
            tree = build_tree(tmp_root / ("case_" + name), "engineering")
            mutator(tree["root"] / relative)
            log_cli(name, False, run_final(
                tree, "engineering", RESULT_DIR / (name + ".json"),
                extra_flags=["--fixture"]))
        log_cli("df3_frozen_branch_pack_enforced_nonfixture", False, run_final(
            bridge_tree(BRIDGE31), "engineering", RESULT_DIR /
            "df3_branch_pack_not_frozen.json"))

        # D-F4: pinned geometry verified against actual members.
        d4_cases = [
            ("df4_plan_split_swapped_rejected",
             lambda doc: [doc["split"].reverse()
                          or doc["shards"][0].update(count=15)
                          or doc["shards"][1].update(count=16)]),
            ("df4_plan_duplicate_member_rejected",
             lambda doc: doc["shards"][1]["names"].__setitem__(
                 0, doc["shards"][0]["names"][0])),
            ("df4_plan_basename_drift_rejected",
             lambda doc: doc["shards"][0]["paths"].__setitem__(
                 0, doc["shards"][0]["paths"][0] + ".bak")),
        ]
        for name, mutate in d4_cases:
            plan_path = mutated_plan(engineering["plan"], mutate)
            try:
                load_a_plan(plan_path, expect_count=31, expect_shard_count=2)
                summary.append({"case": name, "expected_pass": False, "pass": True,
                                "detail": "load_a_plan unexpectedly accepted"})
            except AcceptanceFailure as exc:
                summary.append({"case": name, "expected_pass": False, "pass": False,
                                "detail": str(exc)[:240]})
        # Also through the CLI (plan check runs first inside final).
        for name in ("df4_plan_split_swapped_rejected",
                     "df4_plan_duplicate_member_rejected",
                     "df4_plan_basename_drift_rejected"):
            plan_path = RESULT_DIR / "history" / (name + ".plan.json")
            plan_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(engineering["plan"], plan_path)
            document = json.loads(plan_path.read_text(encoding="utf-8"))
            if "split_swapped" in name:
                document["split"].reverse()
                document["shards"][0]["count"], document["shards"][1]["count"] = \
                    document["shards"][1]["count"], document["shards"][0]["count"]
            elif "duplicate_member" in name:
                document["shards"][1]["names"][0] = \
                    document["shards"][0]["names"][0]
            else:
                document["shards"][0]["paths"][0] = \
                    document["shards"][0]["paths"][0] + ".bak"
            repair_plan_digests(document)
            plan_path.write_text(json.dumps(document, ensure_ascii=False, indent=2)
                                 + "\n", encoding="utf-8", newline="")
            command_tree = dict(engineering)
            command_tree["plan"] = plan_path
            log_cli(name + "_cli", False, run_final(
                command_tree, "engineering", RESULT_DIR / (name + "_cli.json"),
                extra_flags=["--fixture"]))

        # R's recorded initial_driver_failure replication: a 5313 engineering
        # interface tree fed to the official branch is rejected.
        log_cli("df4_bridge5313_as_official_rejected", False, run_final(
            bridge_tree(BRIDGE5313), "official", RESULT_DIR /
            "df4_bridge5313_as_official.json", extra_flags=["--fixture"]))
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    scored = summary
    positive_ok = [c for c in scored if c.get("expected_pass") is True
                   and c.get("pass") is True]
    negative_ok = [c for c in scored if c.get("expected_pass") is False
                   and c.get("pass") is False]
    problems = [c for c in scored
                if (c.get("expected_pass"), c.get("pass")) not in
                ((True, True), (False, False))]
    (RESULT_DIR / "summary_20261014.json").write_text(
        json.dumps({"scope": "competition_acceptance_20261014.df_fixes_attempt2",
                    "cases": summary,
                    "counts": {"positive_ok": len(positive_ok),
                               "negative_ok": len(negative_ok),
                               "problems": len(problems)}},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for case in problems:
        print("PROBLEM", case.get("case"), case.get("exit"),
              (case.get("detail") or case.get("stderr") or "")[:220])
    print(json.dumps({"counts": {"positive_ok": len(positive_ok),
                                 "negative_ok": len(negative_ok),
                                 "problems": len(problems)}}))


if __name__ == "__main__":
    main()
