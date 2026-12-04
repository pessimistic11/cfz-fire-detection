"""Synthetic end-to-end dry run of D's `final` acceptance stage (CPU only).

Builds a synthetic 5313-image manifest, an 11-chunk plan (512x10+193), 11 synthetic
chunk output trees and a merged output tree that obey the frozen C1 output contract,
then invokes the real CLI `final` stage:
  1. clean fixture        -> must PASS
  2. label flip in merged submission -> must FAIL
  3. c1_score drift in merged CSV    -> must FAIL
  4. chunk plan missing one member   -> must FAIL (closure/geometry)
  5. merged receipt binding drift    -> must FAIL

Only synthetic fixture data: no official test images, no model, no GPU, no A/B code.
"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SCRIPTS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.competition_acceptance_20261014.acceptance_core_20261014 import (  # noqa: E402
    C1_COMBINED_LOGICAL_SHA,
    C1_THRESHOLD_REPR,
    fuse_c1,
    label_of_c1,
    sha256_file,
)

C1_DAILY_COUNT = 5313
C1_FULL_PLAN_SIZES = [512] * 10 + [193]
DETAIL_COLUMNS = ["file_name", "old_visual_score", "ext_visual_score", "c1_score",
                  "threshold", "label"]
PYTHON = sys.executable

FUSION_FORMULA = "c1_score = (float(p_old) + float(p_ext)) / 2.0"


def synthetic_name(i):
    return "syn%04d.jpg" % i


def scores_for(i):
    p_old = (0.010 * (i % 97 + 1)) % 1.0
    p_ext = (0.017 * (i % 89 + 1)) % 1.0
    return p_old, p_ext, fuse_c1(p_old, p_ext), label_of_c1(fuse_c1(p_old, p_ext))


def build_manifest(root):
    records = []
    for i in range(C1_DAILY_COUNT):
        p_old, p_ext, c1, _ = scores_for(i)
        records.append({"file_name": synthetic_name(i),
                        "sha256": format(i, '064x'), "bytes": 1000 + i,
                        "zip_crc32": "%08x" % i, "width": 2560, "height": 1440,
                        "mode": "RGB"})
    manifest = {"schema_version": 1, "scope": "official_test_release_20261014",
                "count": C1_DAILY_COUNT, "records": records,
                "pdf_sha256": "b" * 64, "zip_sha256": "c" * 64, "candidate": "C1",
                "threshold": float(C1_THRESHOLD_REPR),
                "model_logical_sha256": C1_COMBINED_LOGICAL_SHA, "synthetic": True}
    path = root / "manifest_20261014.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    csv_path = root / "manifest_20261014.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return path, csv_path


def build_chunk_plan(names, path):
    chunks = []
    cursor = 0
    for size in C1_FULL_PLAN_SIZES:
        members = [{"file_name": n} for n in names[cursor:cursor + size]]
        chunks.append({"index": len(chunks), "members": members})
        cursor += size
    document = {"schema_version": 1, "chunk_size": 512, "chunks": chunks,
                "synthetic": True}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def csv_bytes(rows):
    import io
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=DETAIL_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def submission_bytes(rows):
    return json.dumps({r["file_name"]: int(r["label"]) for r in rows},
                      ensure_ascii=False, indent=1) + "\n"


def write_outputs(out_dir, rows, extra_receipt=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "predictions.csv"
    submission_path = out_dir / "submission.json"
    csv_path.write_text(csv_bytes(rows), encoding="utf-8", newline="")
    submission_path.write_text(submission_bytes(rows), encoding="utf-8")
    receipt = {"pass": True, "candidate": "C1", "threshold": C1_THRESHOLD_REPR,
               "images": len(rows),
               "submission_sha256": sha256_file(submission_path),
               "predictions_sha256": sha256_file(csv_path),
               "combined_pack_sha256": C1_COMBINED_LOGICAL_SHA,
               "synthetic": True}
    receipt.update(extra_receipt or {})
    receipt_path = out_dir / "run_receipt.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n",
                            encoding="utf-8")
    return csv_path, submission_path, receipt_path


def build_chunk_trees(root, names, plan):
    chunk_dirs = []
    cursor = 0
    for chunk_index, size in enumerate(C1_FULL_PLAN_SIZES):
        rows = []
        for offset in range(size):
            name = names[cursor + offset]
            index = int(name[3:7])
            p_old, p_ext, c1, label = scores_for(index)
            rows.append({"file_name": name, "old_visual_score": repr(p_old),
                         "ext_visual_score": repr(p_ext), "c1_score": repr(c1),
                         "threshold": C1_THRESHOLD_REPR, "label": str(label)})
        cursor += size
        chunk_dir = root / ("chunk_%02d" % chunk_index)
        _, _, receipt_path = write_outputs(chunk_dir, rows)
        # rename to the frozen run_c1 layout so the CLI finds the expected names
        (chunk_dir / "predictions.csv").rename(chunk_dir / "predictions_20261011.csv")
        (chunk_dir / "submission.json").rename(chunk_dir / "submission_20261011.json")
        (chunk_dir / "run_receipt.json").rename(chunk_dir / "run_receipt_20261011.json")
        chunk_dirs.append(chunk_dir)
    return chunk_dirs


def build_merged(root, names, chunk_dirs):
    merged = root / "merged"
    shutil.rmtree(merged, ignore_errors=True)
    rows = []
    for chunk_dir in chunk_dirs:
        with (chunk_dir / "predictions_20261011.csv").open("r", encoding="utf-8",
                                                           newline="") as handle:
            rows.extend(list(csv.DictReader(handle)))
    rows.sort(key=lambda r: r["file_name"])
    csv_path, submission_path, _ = write_outputs(merged, rows)
    (merged / "predictions.csv").rename(merged / "predictions_20261014.csv")
    (merged / "submission.json").rename(merged / "submission_20261014.json")
    merged_receipt = {
        "pass": True, "candidate": "C1", "threshold": C1_THRESHOLD_REPR,
        "images": len(rows),
        "submission_sha256": sha256_file(merged / "submission_20261014.json"),
        "predictions_sha256": sha256_file(merged / "predictions_20261014.csv"),
        "manifest_sha256": sha256_file(root / "manifest_20261014.json"),
        "chunk_plan_sha256": sha256_file(root / "chunk_plan_20261014.json"),
        "environment_sha256": sha256_file(root / "environment_20261014.json"),
        "formula": FUSION_FORMULA, "synthetic": True}
    (merged / "merged_run_receipt_20261014.json").write_text(
        json.dumps(merged_receipt, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    return merged


def build_environment(root):
    path = root / "environment_20261014.json"
    path.write_text(json.dumps({"python_version": "3.11.0", "executable": PYTHON,
                                "synthetic": True}), encoding="utf-8")
    return path


def run_final(root, merged, manifest, chunk_plan_path, chunk_args, out_path):
    command = [PYTHON, "-m", "scripts.competition_acceptance_20261014"
               ".acceptance_runner_20261014", "final",
               "--merged-dir", str(merged),
               "--manifest", str(manifest),
               "--manifest-csv", str(root / "manifest_20261014.csv"),
               "--chunk-plan", str(chunk_plan_path),
               "--package", "unused-in-fixture",
               "--fixture",
               "--manifest-sha256-expected", sha256_file(manifest),
               "--project-root", str(PROJECT_ROOT),
               "--out", str(out_path)]
    for chunk_id, path in chunk_args:
        command += ["--chunk", "%d=%s" % (chunk_id, path)]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=1800,
                               cwd=str(PROJECT_ROOT))
    return completed


def flip_one_label(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    first_key = min(document)
    document[first_key] = 1 - document[first_key]
    path.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n",
                    encoding="utf-8")


def drift_one_c1(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[7]["c1_score"] = repr(float(rows[7]["c1_score"]) + 1e-12)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAIL_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def shrink_chunk_plan(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    document["chunks"][-1]["members"] = document["chunks"][-1]["members"][:-1]
    path.write_text(json.dumps(document), encoding="utf-8")


def drift_merged_receipt(path):
    receipt = json.loads(path.read_text(encoding="utf-8"))
    receipt["predictions_sha256"] = "0" * 64
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n",
                    encoding="utf-8")


def main():
    root = Path(tempfile_root())
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    receipts = root / "receipts"
    manifest, _ = build_manifest(root)
    names = [r["file_name"] for r in
             json.loads(manifest.read_text(encoding="utf-8"))["records"]]
    chunk_plan_path = build_chunk_plan(names, root / "chunk_plan_20261014.json")
    build_environment(root)
    chunk_dirs = build_chunk_trees(root, names, chunk_plan_path)
    merged = build_merged(root, names, chunk_dirs)
    chunk_args = list(enumerate(chunk_dirs))

    def case(name):
        path = receipts / (name + ".json")
        return run_final(root, merged, manifest, chunk_plan_path, chunk_args,
                         out_path=path), path

    results = []
    results.append(("clean_fixture", *case("clean_fixture")))
    flip_one_label(merged / "submission_20261014.json")
    results.append(("label_flip", *case("label_flip")))
    flip_one_label(merged / "submission_20261014.json")  # restore
    drift_one_c1(merged / "predictions_20261014.csv")
    results.append(("c1_drift", *case("c1_drift")))
    build_merged(root, names, chunk_dirs)  # rebuild merged clean
    shrink_chunk_plan(chunk_plan_path)
    results.append(("plan_shrunk", *case("plan_shrunk")))
    build_chunk_plan(names, chunk_plan_path)  # restore
    drift_merged_receipt(merged / "merged_run_receipt_20261014.json")
    results.append(("receipt_binding_drift", *case("receipt_binding_drift")))

    summary = []
    for name, completed, path in results:
        outcome = "PASS" if completed.returncode == 0 else "FAIL"
        ok = (completed.returncode == 0) if name == "clean_fixture" \
            else (completed.returncode != 0)
        detail = ""
        if not ok or name == "clean_fixture":
            if Path(path).exists():
                document = json.loads(Path(path).read_text(encoding="utf-8"))
                failing = [c for c, v in document["checks"].items() if not v["pass"]]
                detail = "failing_checks=" + json.dumps(
                    {c: document["checks"][c].get("detail", "") for c in failing},
                    ensure_ascii=True)[:600]
            else:
                detail = (completed.stderr.strip()
                          or completed.stdout.strip())[:400]
        summary.append({"case": name, "outcome": outcome, "as_expected": ok,
                        "detail": detail})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def tempfile_root():
    import tempfile
    return Path(tempfile.mkdtemp(prefix="d_final_fixture_"))


if __name__ == "__main__":
    main()
