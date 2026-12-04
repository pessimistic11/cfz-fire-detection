from __future__ import annotations

import json
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path, PurePosixPath

from .common import MODEL_ID, REVISION, N3_RUNS, check_rows, complete_stage, default_protocol, new_stage, read_csv, read_json, sha256, write_json

CODE_FILES = ["__init__.py", "common.py", "metrics.py", "features.py", "evaluation.py", "bundle.py", "cli.py", "cloud.py", "verify_results.py", "safe_unpack.py"]


def download_model(output):
    stage = new_stage(output)
    try:
        for name in ["config.json", "model.safetensors", "README.md"]:
            url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}"
            request = urllib.request.Request(url, headers={"User-Agent": "fire-image-classifier/1.0"})
            started, count = time.monotonic(), 0
            with urllib.request.urlopen(request, timeout=120) as response, (stage/(name+".part")).open("xb") as out:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    count += len(chunk)
                    if count % (16 << 20) == 0:
                        print(f"DOWNLOAD {name} {count//1048576} MiB {time.monotonic()-started:.0f}s", flush=True)
            (stage/(name+".part")).rename(stage/name)
        config = read_json(stage/"config.json")
        if config.get("hidden_size") != 768 or config.get("patch_size") != 14 or config.get("model_type") != "dinov2":
            raise ValueError("unexpected DINOv2 architecture")
        write_json(stage/"origin.json", {"model_id": MODEL_ID, "revision": REVISION, "source": "official Hugging Face snapshot", "downloaded_without_credentials": True})
        complete_stage(stage, {"model_id": MODEL_ID, "revision": REVISION})
        return {"model_dir": str(stage), "weight_sha256": sha256(stage/"model.safetensors")}
    except Exception as exc:
        # Signed CDN redirect URLs must not enter project logs.
        write_json(stage/"failed.json", {"type": type(exc).__name__, "http_status": getattr(exc, "code", None)})
        raise RuntimeError("public model download failed; preserved attempt, see failed.json") from None


def prepare(project, model_dir, output):
    from .common import verified_stage
    project, model_dir = Path(project), Path(model_dir)
    verified_stage(model_dir, {"model_id": MODEL_ID, "revision": REVISION})
    frozen = read_json(project/"configs/frozen_candidates/20260830_n3_submission_baseline.json")
    for item in frozen["weights"] + frozen["configs"]:
        name = item.get("repo_path", item.get("path"))
        if sha256(project/name) != item["sha256"]:
            raise ValueError("frozen N3 asset changed: " + name)
    baseline_path = N3_RUNS/"calibration/pooled_oof_predictions.csv"
    if sha256(baseline_path) != frozen["authoritative_oof"]["sha256"]:
        raise ValueError("N3 OOF hash mismatch")
    labels = read_json(project/"train/train_image.json")
    rows = read_csv(project/"data/n3_20260820/official1100_grouped_folds.csv")
    check_rows(rows)
    if set(labels) != {r["file_name"] for r in rows}:
        raise ValueError("official label/manifest members mismatch")
    stage = new_stage(output)
    image_manifest = []
    for row in rows:
        filename = row["file_name"]
        if Path(filename).name != filename or "/" in filename or "\\" in filename:
            raise ValueError("unsafe image filename")
        if int(row["label"]) != labels[filename] or type(labels[filename]) is not int:
            raise ValueError("official label mismatch")
        src = project/"train/images"/filename
        if sha256(src) != row["sha256"]:
            raise ValueError("official image hash changed: " + filename)
        destination = stage/"images"/filename
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(src, destination)
        image_manifest.append({"file_name": filename, "label": labels[filename], "fold": int(row["fold"]), "source_family": row["source_family"],
                               "sha256": row["sha256"], "bundle_path": "images/"+filename})
    write_json(stage/"image_manifest.json", image_manifest)
    config = default_protocol()
    write_json(stage/"protocol.json", config)
    for source, dest in [(project/"train/train_image.json", "train_image.json"), (project/"train/train_coco.json", "train_coco.json"),
                         (project/"data/n3_20260820/official1100_grouped_folds.csv", "folds.csv"), (baseline_path, "baseline.csv"),
                         (project/"configs/frozen_candidates/20260830_n3_submission_baseline.json", "n3_frozen.json"),
                         (project/"requirements-image-classifier.txt", "requirements.txt"),
                         (project/"scripts/image_classifier_20261001/bootstrap_cloud.sh", "bootstrap_cloud.sh"),
                         (project/"tests/test_image_classifier_20261001.py", "tests/test_image_classifier_20261001.py")]:
        target = stage/dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for name in CODE_FILES:
        target = stage/"scripts/image_classifier_20261001"/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(project/"scripts/image_classifier_20261001"/name, target)
    for source in ["scripts/__init__.py", "scripts/school_selection/__init__.py", "scripts/school_selection/official_json.py"]:
        target = stage/source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(project/source, target)
    for name in ["config.json", "model.safetensors", "README.md", "origin.json"]:
        target = stage/"model"/name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(model_dir/name, target)
    write_json(stage/"experiment_plan.json", {"outer_folds": 5, "inner_fits": 20, "outer_fits": 5, "gpu_work_started": False,
                                               "candidate": "DINOv2 frozen CLS + logistic regression", "n3_unchanged": True})
    files = {p.relative_to(stage).as_posix(): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in sorted(stage.rglob("*")) if p.is_file()}
    write_json(stage/"bundle_manifest.json", {"schema_version": 1, "files": files, "allowlist": True, "protected_data_included": False})
    verify_bundle(stage)
    return {"bundle": str(stage), "files": len(files), "images": len(image_manifest)}


def verify_bundle(bundle):
    bundle = Path(bundle)
    manifest = read_json(bundle/"bundle_manifest.json")
    actual = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file() and p.name != "bundle_manifest.json"}
    if actual != set(manifest["files"]):
        raise ValueError("bundle file members changed (run from outside bundle; disable pyc)")
    for name, item in manifest["files"].items():
        posix = PurePosixPath(name)
        if posix.is_absolute() or ".." in posix.parts or "\\" in name or ":" in name or (bundle/name).is_symlink():
            raise ValueError("unsafe bundle path")
        if any(part.lower() in {".secrets", "private", ".git"} or "blind" in part.lower() or "lockbox" in part.lower() for part in posix.parts):
            raise ValueError("protected path in bundle")
        path = bundle/name
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError("bundle hash mismatch: " + name)
    config = read_json(bundle/"protocol.json")
    if config != default_protocol():
        raise ValueError("experiment protocol differs from frozen v1")
    rows = read_json(bundle/"image_manifest.json")
    check_rows(rows)
    if sum(r["label"] for r in rows) != 864:
        raise ValueError("official class counts mismatch")
    if {r["bundle_path"] for r in rows} != {name for name in actual if name.startswith("images/")}:
        raise ValueError("official image file membership mismatch")
    labels = read_json(bundle/"train_image.json")
    if set(labels) != {r["file_name"] for r in rows} or any(type(v) is not int or v not in (0, 1) for v in labels.values()):
        raise ValueError("official label membership/type mismatch")
    for r in rows:
        if labels[r["file_name"]] != r["label"] or manifest["files"][r["bundle_path"]]["sha256"] != r["sha256"]:
            raise ValueError("label or image hash mismatch")
    from .metrics import summarize
    baseline = read_csv(bundle/"baseline.csv")
    member = {r["file_name"]: r for r in rows}
    if len(baseline) != 1100 or len({r["file_name"] for r in baseline}) != 1100 or set(member) != {r["file_name"] for r in baseline}:
        raise ValueError("baseline coverage mismatch")
    for row in baseline:
        r = member[row["file_name"]]
        if int(row["true_label"]) != r["label"] or int(row["fold"]) != r["fold"] or row["source_family"] != r["source_family"]:
            raise ValueError("baseline labels/sources mismatch")
    anchor = summarize([int(r["true_label"]) for r in baseline], predictions=[int(r["pred"]) for r in baseline])
    if tuple(anchor[k] for k in ["tp", "fp", "fn", "tn"]) != (818, 158, 46, 78):
        raise ValueError("baseline frozen anchor mismatch")
    return {"verified": True, "files": len(actual), "images": len(rows), "gpu_work_started": False}


def pack_bundle(bundle, archive):
    verify_bundle(bundle)
    archive = Path(archive)
    if archive.exists():
        raise FileExistsError("archive already exists")
    with tarfile.open(archive, "x:gz") as tar:
        for path in sorted(Path(bundle).rglob("*")):
            if path.is_file():
                tar.add(path, arcname=path.relative_to(bundle).as_posix(), recursive=False)
    write_json(archive.with_suffix(archive.suffix+".json"), {"archive": str(archive), "sha256": sha256(archive), "bytes": archive.stat().st_size})
    return {"archive": str(archive), "sha256": sha256(archive), "bytes": archive.stat().st_size}


def unpack_bundle(archive, destination):
    destination = new_stage(destination)
    with tarfile.open(archive, "r:gz") as tar:
        seen = set()
        for member in tar.getmembers():
            path = PurePosixPath(member.name)
            if not member.isfile() or path.is_absolute() or ".." in path.parts or ":" in member.name or "\\" in member.name or member.name in seen:
                raise ValueError("unsafe or duplicate archive entry")
            seen.add(member.name)
        # Manual extraction also supports early Python 3.11 patch releases.
        for member in tar.getmembers():
            target = destination/member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open("xb") as out:
                shutil.copyfileobj(source, out)
    return verify_bundle(destination)


def export_candidate(bundle, final_dir, output):
    """Build an independent inference package without training images or labels."""
    from .common import protocol_hash, verified_stage
    verify_bundle(bundle)
    verified_stage(final_dir)
    bundle, final_dir = Path(bundle), Path(final_dir)
    config, head = read_json(bundle/"protocol.json"), read_json(final_dir/"head.json")
    if head["protocol_hash"] != protocol_hash(config) or head["encoder_sha256"] != sha256(bundle/"model/model.safetensors"):
        raise ValueError("candidate encoder/protocol mismatch")
    inputs = {"head": sha256(final_dir/"head.json"), "protocol": protocol_hash(config), "encoder": head["encoder_sha256"]}
    if (Path(output)/"complete.json").exists():
        verified_stage(output, inputs)
        return str(output)
    stage = new_stage(output)
    for source, target in [(final_dir/"head.json", stage/"head.json"), (bundle/"protocol.json", stage/"protocol.json"),
                           (bundle/"requirements.txt", stage/"requirements.txt")]:
        shutil.copy2(source, target)
    shutil.copytree(bundle/"model", stage/"model")
    shutil.copytree(bundle/"scripts", stage/"scripts")
    for name in ["environment.json", "requirements.freeze.txt"]:
        if (final_dir.parent/name).is_file():
            shutil.copy2(final_dir.parent/name, stage/name)
    write_json(stage/"freeze.json", {**inputs, "model_id": MODEL_ID, "revision": REVISION,
                                     "threshold": head["threshold"], "default_submission": "N3",
                                     "qualification": "metric pass; requires inference and local result verification",
                                     "training_images_included": False})
    complete_stage(stage, inputs)
    return str(stage)
