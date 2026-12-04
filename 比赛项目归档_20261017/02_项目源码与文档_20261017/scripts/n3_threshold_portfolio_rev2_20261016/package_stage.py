"""P4 package stage: submission-ready JSONs, the small N3 model pack, offline recheck.

- copies the three G1-accepted JSONs byte-for-byte into ``submission_ready_20261016``
  with a SHA256SUMS file and a mapping document (candidate -> threshold -> sha -> order);
- builds the small delivery pack (three N3 weights, self-contained entry, protocol,
  environment record, reproduce commands; no test images, no credentials, no screenshots);
- runs one out-of-pack offline recheck on the training anchor sets (never a re-scoring of
  the 5313 test images) and records the evidence.
"""
from __future__ import annotations

import json
import shutil
import tarfile
from pathlib import Path

from .common import (
    MODELS,
    PROTOCOL_PATH,
    REUSE_SOURCE_RUN_ROOT,
    PRECISION_PROFILE,
    PYTHON_EXE,
    SCOPE,
    StateError,
    SUBMISSION_ORDER,
    THRESHOLD_DECIMALS,
    ensure_dir,
    object_sha,
    read_json,
    run_logged,
    sha256_file,
    utc_now,
    write_json,
    write_stage_state,
    write_text_atomic,
)
from .accept_stage import validate_g1_signoff
from .labels import label_of, threshold_value
from .prepare_stage import load_members

PACK_DIR_NAME = "n3_model_pack_rev2_20261016"


def _copy_accepted_jsons(run_root: Path, signoff: dict) -> dict:
    ready_dir = ensure_dir(run_root / "submission_ready_20261016")
    mapping = {"schema_version": 1, "scope": f"{SCOPE}_submission_ready", "created_at_utc": utc_now(), "entries": []}
    order_names = {0: "N3_BASE", 1: "N3_LOW", 2: "N3_HIGH"}
    checksums = []
    for index, candidate_id in enumerate(SUBMISSION_ORDER, start=1):
        source = run_root / "candidates" / candidate_id / f"{candidate_id}_20261016.json"
        if sha256_file(source) != signoff["decisions"][candidate_id]["json_sha256"]:
            raise ValueError(f"accepted json changed on disk: {candidate_id}")
        target = ready_dir / f"{index:02d}_{candidate_id}_20261016.json"
        if target.exists():
            raise FileExistsError(f"submission-ready file exists: {target}")
        shutil.copyfile(source, target)
        digest = sha256_file(target)
        checksums.append(f"{digest}  {target.name}")
        accepted = read_json(run_root / "acceptance" / f"acceptance_{candidate_id}_20261016.json")
        mapping["entries"].append({
            "order": index,
            "candidate": candidate_id,
            "variant_name": order_names[index - 1],
            "threshold_decimal": THRESHOLD_DECIMALS[candidate_id],
            "file": target.name,
            "sha256": digest,
            "positive": accepted["positive"],
            "images": accepted["members"],
            "derived_status": "N3_LOW/HIGH are derived candidates; N3_BASE is the original threshold on this platform",
        })
    write_text_atomic(ready_dir / "SHA256SUMS", "\n".join(checksums) + "\n")
    mapping["sha256sums"] = str(ready_dir / "SHA256SUMS")
    mapping["sha256sums_sha256"] = sha256_file(ready_dir / "SHA256SUMS")
    write_json(ready_dir / "mapping_20261016.json", mapping)
    return mapping


def _build_pack(run_root: Path) -> tuple[Path, dict]:
    module_dir = Path(__file__).resolve().parent
    pack_dir = ensure_dir(run_root / "delivery" / PACK_DIR_NAME)
    weights_dir = ensure_dir(pack_dir / "weights")
    weights_entries = []
    for model in MODELS:
        source = Path(model["path"])
        actual = sha256_file(source)
        if actual != model["sha256"]:
            raise ValueError(f"weight sha mismatch for pack: {source}")
        target = weights_dir / source.name
        if target.exists():
            raise FileExistsError(f"pack weight exists: {target}")
        shutil.copyfile(source, target)
        weights_entries.append({"seed": model["seed"], "relative_path": f"weights/{source.name}", "sha256": actual})

    template = module_dir / "pack_entry_template.py"
    shutil.copyfile(template, pack_dir / "n3_predict.py")
    shutil.copyfile(PROTOCOL_PATH, pack_dir / "protocol.json")
    shutil.copyfile(run_root / "engineering" / "environment_20261016.json", pack_dir / "environment_record_20261016.json")

    readme = "\n".join([
        "# N3 三阈值提交模型包（2026-10-16）",
        "",
        "内容：N3 三份全量生产权重（seed20260721/22/23）+ 自包含推理入口 + 冻结协议 + 环境记录。",
        "本包不是视觉模型包（V_official/V_external），不含官方测试图片、密码或内部平台截图。",
        "",
        "## 运行",
        "```",
        "python n3_predict.py --images <图片目录> --model-pack <本包目录> \\",
        "    --output-dir <输出目录> --variant N3_BASE|N3_LOW|N3_HIGH [--device 0] [--microbatch 16]",
        "```",
        "输出：`scores_<variant>_20261016.csv`（逐 seed 未舍入分数 + ensemble + 阈值 + 标签）与",
        "`submission_<variant>_20261016.json`（文件名 → 整数 0/1，提交格式）。",
        "",
        "## 固定契约",
        "- 阈值由本包协议固定（N3_BASE 0.03267567345 / N3_LOW 0.016337836725 / N3_HIGH 0.06535134690），不接受任意阈值覆盖；",
        "- imgsz 640、conf 0.001、iou 0.7、max_det 300、FP32（关闭 TF32），整集 same_shapes 语义，microbatch 默认 16；",
        "- ensemble = math.fsum(三个 seed 分数)/3.0（未舍入）；",
        "- 环境记录见 `environment_record_20261016.json`（torch 2.11.0+cu128 / ultralytics 8.4.78）。",
        "",
        "## 复现命令",
        "```",
        "python n3_predict.py --images <目录> --model-pack . --output-dir out --variant N3_BASE --device 0",
        "```",
        "",
    ])
    write_text_atomic(pack_dir / "README.md", readme)

    files = {}
    for path in sorted(pack_dir.rglob("*")):
        if path.is_file() and path.name != "pack_manifest_20261016.json":
            files[path.relative_to(pack_dir).as_posix()] = sha256_file(path)
    manifest = {
        "schema_version": 1,
        "scope": f"{SCOPE}_model_pack",
        "created_at_utc": utc_now(),
        "weights": weights_entries,
        "files": files,
        "precision_profile": PRECISION_PROFILE,
        "pack_sha256": object_sha({"weights": weights_entries, "files": files}),
        "thresholds": {entry["id"]: str(entry["value_decimal"]) for entry in [
            {"id": "N3_BASE", "value_decimal": "0.03267567345"},
            {"id": "N3_LOW", "value_decimal": "0.016337836725"},
            {"id": "N3_HIGH", "value_decimal": "0.06535134690"},
        ]},
    }
    write_json(pack_dir / "pack_manifest_20261016.json", manifest)

    # normalized archive (deterministic metadata), original directory kept alongside
    tar_path = pack_dir.parent / f"{PACK_DIR_NAME}.tar"
    if tar_path.exists():
        raise FileExistsError(f"pack tar exists: {tar_path}")
    with tarfile.open(tar_path, "w") as tar:
        for path in sorted(pack_dir.rglob("*")):
            if not path.is_file():
                continue
            info = tar.gettarinfo(str(path), arcname=f"{PACK_DIR_NAME}/{path.relative_to(pack_dir).as_posix()}")
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with path.open("rb") as handle:
                tar.addfile(info, handle)
    manifest["archive"] = {"path": str(tar_path), "sha256": sha256_file(tar_path), "normalized": True}
    write_json(pack_dir / "pack_manifest_20261016.json", manifest)
    return pack_dir, manifest


def _offline_recheck(run_root: Path, pack_dir: Path) -> dict:
    import csv
    import math

    recheck_root = ensure_dir(run_root / "delivery" / "offline_recheck_20261016")
    plan = read_json(REUSE_SOURCE_RUN_ROOT / "engineering" / "anchor_plan_20261016.json")
    seed_order = (20260721, 20260722, 20260723)
    results = {}
    for set_id, variant in (("B", "N3_BASE"), ("D", "N3_BASE")):
        members = plan["sets"][set_id]["members"]
        images_dir = ensure_dir(recheck_root / f"images_{set_id}")
        for member in members:
            target = images_dir / member["file_name"]
            if not target.exists():
                shutil.copyfile(member["path"], target)
        out_dir = recheck_root / f"out_{set_id}"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        run = run_logged(
            [
                str(PYTHON_EXE), str(pack_dir / "n3_predict.py"),
                "--images", str(images_dir), "--model-pack", str(pack_dir),
                "--output-dir", str(out_dir), "--variant", variant, "--device", "0", "--microbatch", "16",
            ],
            cwd=recheck_root,
            log_path=run_root / "logs" / f"offline_recheck_{set_id}.log",
        )
        if run["exit_code"] != 0:
            raise RuntimeError(f"offline recheck failed for set {set_id}: {run}")

        anchor_maps = {}
        for seed in seed_order:
            anchor_path = REUSE_SOURCE_RUN_ROOT / "engineering" / "anchor" / "runs" / set_id / f"bounded16__seed{seed}" / "scores_20261016.jsonl"
            from .common import read_jsonl

            anchor_maps[seed] = {row["file_name"]: float(row["score"]) for row in read_jsonl(anchor_path)}

        per_seed_max = 0.0
        worst = None
        label_diffs = {candidate: 0 for candidate in SUBMISSION_ORDER}
        with (out_dir / f"scores_{variant}_20261016.csv").open(encoding="utf-8", newline="") as handle:
            for pack_row in csv.DictReader(handle):
                name = pack_row["file_name"]
                pack_seeds = [float(pack_row[f"seed{seed}"]) for seed in seed_order]
                anchor_seeds = [anchor_maps[seed][name] for seed in seed_order]
                for seed, pack_value, anchor_value in zip(seed_order, pack_seeds, anchor_seeds):
                    delta = abs(pack_value - anchor_value)
                    if delta > per_seed_max:
                        per_seed_max = delta
                        worst = {"file_name": name, "seed": seed, "delta": delta}
                pack_ensemble = math.fsum(pack_seeds) / 3.0
                anchor_ensemble = math.fsum(anchor_seeds) / 3.0
                for candidate_id in SUBMISSION_ORDER:
                    if label_of(pack_ensemble, threshold_value(candidate_id)) != label_of(anchor_ensemble, threshold_value(candidate_id)):
                        label_diffs[candidate_id] += 1
        results[set_id] = {
            "members": len(members),
            "max_abs_per_seed_score_diff": per_seed_max,
            "worst": worst,
            "tolerance": 2e-6,
            "within_tolerance": per_seed_max <= 2e-6,
            "three_threshold_label_diffs": label_diffs,
            "run": run,
        }
    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_offline_recheck",
        "created_at_utc": utc_now(),
        "pack": str(pack_dir),
        "sets": results,
        "pass": all(block["within_tolerance"] and all(v == 0 for v in block["three_threshold_label_diffs"].values()) for block in results.values()),
        "notes": ["Recheck uses training anchor sets only (B=8, D=17); the 5313 test set is never re-scored for packing."],
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    write_json(recheck_root / "offline_recheck_receipt.json", receipt)
    return receipt


def _require_offline_recheck(run_root: Path, recheck: dict) -> None:
    """A failed package replay cannot produce a delivery-ready receipt."""
    if recheck.get("pass") is True:
        return
    failure = {
        "scope": f"{SCOPE}_delivery_failure",
        "state": "FAILED_OFFLINE_RECHECK",
        "created_at_utc": utc_now(),
        "offline_recheck": recheck,
    }
    write_json(Path(run_root) / "delivery" / "offline_recheck_failure_20261016.json",
               failure, refuse_existing=True)
    write_stage_state(Path(run_root), "delivery", "FAILED_OFFLINE_RECHECK", {
        "reason": "offline package recheck did not pass",
    })
    raise StateError("offline package recheck failed; delivery is not ready")


def run_package(run_root: Path) -> dict:
    run_root = Path(run_root)
    members_identity, _ = load_members(run_root)
    signoff_validation = validate_g1_signoff(run_root)
    signoff = signoff_validation["signoff"]

    mapping = _copy_accepted_jsons(run_root, signoff)
    pack_dir, manifest = _build_pack(run_root)
    recheck = _offline_recheck(run_root, pack_dir)
    _require_offline_recheck(run_root, recheck)

    delivery_dir = ensure_dir(run_root / "delivery")
    report_lines = [
        "# N3 三阈值交付报告（2026-10-16）",
        "",
        f"- 生成时间（UTC）：{utc_now()}",
        f"- 运行根：`{run_root}`",
        f"- G1 签署：`{signoff_validation['signoff_sha256']}`（reviewer: {signoff['reviewer']['id']}）",
        "",
        "## 三份提交文件（提交顺序 BASE → LOW → HIGH）",
        "",
        "| 顺序 | 候选 | 阈值 | 文件名 | SHA256 | 判正数 |",
        "|---|---|---|---|---|---|",
    ]
    for entry in mapping["entries"]:
        report_lines.append(
            f"| {entry['order']} | {entry['candidate']} | {entry['threshold_decimal']} | {entry['file']} | `{entry['sha256']}` | {entry['positive']} |"
        )
    report_lines += [
        "",
        "## 模型包",
        f"- 目录：`{pack_dir}`；归档：`{manifest['archive']['path']}`（`{manifest['archive']['sha256']}`）",
        f"- pack_sha256：`{manifest['pack_sha256']}`",
        f"- 包外离线补核：{'通过' if recheck['pass'] else '未通过'}（训练锚点集 B/D，最大逐 seed 分数差 {max(b['max_abs_per_seed_score_diff'] for b in recheck['sets'].values()):.2e}）",
        "",
        "## 下一步（用户执行）",
        "1. 按 BASE → LOW → HIGH 顺序在平台上传 `submission_ready_20261016/` 中对应 JSON 原文件；",
        "2. 每日额度与截止以平台为准，不假设额度跨日累计；三版有重复时跳过重复版本；",
        "3. 记录平台回执（时间、完整 SHA、F1/Precision/Recall）；不据首个 N3 分数临时新增阈值；",
        "4. 当前已知最高分 0.5973（V_AND）保留；若三版未超该分，不承诺提分。",
        "",
        "## 边界声明",
        "- 本报告仅覆盖 N3 三阈值派生与交付，不改动原冻结 N3、默认入口与其他候选；",
        "- 未发生任何付费资源使用（本地 4060 GPU）；未发生平台提交。",
    ]
    write_text_atomic(delivery_dir / "delivery_report_20261016.md", "\n".join(report_lines) + "\n")

    receipt = {
        "schema_version": 1,
        "scope": f"{SCOPE}_delivery",
        "created_at_utc": utc_now(),
        "state": "DELIVERY_READY_AWAITING_USER_UPLOAD",
        "submission_ready": str(run_root / "submission_ready_20261016"),
        "mapping": mapping,
        "pack": {"dir": str(pack_dir), "manifest": manifest},
        "offline_recheck": recheck,
        "g1_signoff_sha256": signoff_validation["signoff_sha256"],
        "user_actions_required": [
            "upload submission_ready_20261016 json files in BASE/LOW/HIGH order",
            "record platform receipts (time, sha, F1/Precision/Recall, downloaded file)",
        ],
        "notes": [
            "No platform submission performed by the agent.",
            "Original frozen N3 defaults and demo entries unchanged.",
        ],
    }
    receipt["receipt_sha256"] = object_sha(receipt)
    write_json(delivery_dir / "delivery_receipt_20261016.json", receipt)
    return receipt
