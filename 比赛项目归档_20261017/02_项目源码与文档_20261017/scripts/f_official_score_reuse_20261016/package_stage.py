"""P3 package stage: CPU-only closure, delivery manifest, and the read-only submission copy.

``--prepare-only`` performs the full CPU closure (pack member byte re-verification, import
provenance re-assertion, chain receipts) and writes a delivery draft; it never creates the
final ``submission_ready`` copy.  The final mode requires the signed G1 and only then
copies the candidate JSON byte-for-byte.  No GPU work happens here, and the agent never
uploads anything.
"""
from __future__ import annotations

from pathlib import Path

from .accept_stage import G1_RELATIVE, validate_g1_signoff
from .common import (
    PACK_DIR,
    SCOPE,
    THRESHOLD_DECIMAL,
    InputError,
    StateError,
    ensure_dir,
    object_sha,
    read_json,
    sealed_path,
    sha256_file,
    utc_now,
    write_json,
    write_stage_state,
)
from .pack_io import _assert_pack_paths

SUBMISSION_JSON_NAME = "F_official_20261016.json"


def _cpu_closure(run_root: Path) -> dict:
    """Re-verify the original pack member bytes and the recorded import provenance."""
    inputs_manifest = read_json(run_root / "inputs" / "inputs_manifest_20261016.json")
    sealed_manifest_path = sealed_path(run_root, inputs_manifest, "pack_manifest")
    sealed_manifest = read_json(sealed_manifest_path)
    if sha256_file(sealed_manifest_path) != inputs_manifest["sealed_inputs"]["pack_manifest"]["sha256"]:
        raise StateError("sealed pack manifest sha drift")

    failures = []
    members = sealed_manifest["members"]
    if len(members) != 28:
        raise StateError("pack member count drift")
    for relative, info in members.items():
        path = PACK_DIR / relative
        if not path.is_file() or path.stat().st_size != info["bytes"] or sha256_file(path) != info["sha256"]:
            failures.append(relative)
    if failures:
        raise StateError(f"pack member byte verification failed: {failures[:5]}")

    for tag in ("a31", "b17"):
        receipt = read_json(run_root / "engineering" / f"{tag}_anchor_receipt_20261016.json")
        for seed_key, worker_receipt in receipt["ynowner"]["worker_receipts"].items():
            _assert_pack_paths(worker_receipt, f"cpu closure {tag} seed {seed_key}")
        ref = receipt["reference"]["run_receipt"]
        if ref.get("pack_sha256") != inputs_manifest["pack_verify"]["pack_sha256"]:
            raise StateError(f"reference pack binding drift: {tag}")

    derive = read_json(run_root / "candidates" / "derive_receipt_20261016.json")
    json_path = run_root / "candidates" / f"F_official_20261016.json"
    if sha256_file(json_path) != derive["json_sha256"]:
        raise StateError("candidate json sha drift at package")

    return {"members_verified": len(members), "candidate_json_sha256": derive["json_sha256"],
            "pack_logical_sha256": inputs_manifest["pack_verify"]["pack_sha256"],
            "note": "CPU-only closure: the GPU anchor reference came from the byte-verified pack; no redundant GPU battery was re-run"}


def _delivery_manifest(run_root: Path, closure: dict, g1_sha: str | None) -> dict:
    inputs_manifest = read_json(run_root / "inputs" / "inputs_manifest_20261016.json")
    derive = read_json(run_root / "candidates" / "derive_receipt_20261016.json")
    sealed_manifest = read_json(sealed_path(run_root, inputs_manifest, "pack_manifest"))
    manifest = {
        "schema_version": 1,
        "scope": f"{SCOPE}_delivery",
        "created_at_utc": utc_now(),
        "candidate": "F_official",
        "definition": "0.5 * YN_3seed_mean + 0.5 * adapted_visual_probability",
        "threshold_decimal": THRESHOLD_DECIMAL,
        "comparison": ">=",
        "submission_json": SUBMISSION_JSON_NAME,
        "submission_json_sha256": derive["json_sha256"],
        "positive": derive["positive"],
        "negative": derive["negative"],
        "model_pack": {
            "path": str(PACK_DIR),
            "logical_sha256": inputs_manifest["pack_verify"]["pack_sha256"],
            "manifest_sha256": inputs_manifest["sealed_inputs"]["pack_manifest"]["sha256"],
            "member_shas": {rel: info["sha256"] for rel, info in sealed_manifest["members"].items()},
            "offline_run": (
                "for arbitrary new images use the original full entry from the pack copy, e.g. "
                "python -m scripts.f1_candidate_delivery_20261007.predict --pack <pack> --images <dir-or-json-list> "
                "--out <fresh-dir> --device cuda --batch 16 (pack-only PYTHONPATH)"),
            "reuse_tool_note": (
                "scripts.f_official_score_reuse_20261016 is an internal acceleration/reuse entry for the frozen "
                "5313 set only; it is not a standalone model and does not replace the full F pack."),
        },
        "visual_probability_source": {
            "csv": inputs_manifest["sealed_inputs"]["visual_csv"]["source"],
            "csv_sha256": inputs_manifest["sealed_inputs"]["visual_csv"]["sha256"],
            "reuse_bridge": "inputs/visual_reuse_bridge_20261016.json",
        },
        "evidence": {
            "g0_draft": "release/G0_draft_unsigned_20261016.json",
            "g1_signoff": g1_sha,
            "anchor_comparison": "engineering/anchor_comparison_20261016.json",
            "merged_receipt": "merged/merged_receipt_20261016.json",
            "acceptance_receipt": "acceptance/acceptance_F_official_20261016.json",
        },
        "cpu_closure": closure,
        "upload_policy": "the agent never uploads; the user uploads and owns the platform submission decision",
    }
    manifest["manifest_sha256"] = object_sha(manifest)
    return manifest


def run_package(run_root: Path, *, prepare_only: bool, g1_path: Path | None = None) -> dict:
    run_root = Path(run_root)
    for stage, expected in (("inputs", "INPUTS_VERIFIED"), ("engineering", "ENGINEERING_VERIFIED"),
                            ("merged", "VERIFIED"), ("candidates", "ACCEPTED_EVIDENCE_COMPLETE")):
        state = read_json(run_root / "state" / f"state_{stage}_20261016.json")
        if state.get("state") != expected:
            raise StateError(f"package requires {stage}={expected}, found {state.get('state')}")

    closure = _cpu_closure(run_root)
    delivery_dir = ensure_dir(run_root / "delivery")

    if prepare_only:
        target = delivery_dir / "prepare_only_20261016"
        if target.exists():
            raise StateError(f"prepare_only output already exists: {target}")
        ensure_dir(target)
        derive = read_json(run_root / "candidates" / "derive_receipt_20261016.json")
        json_copy = target / SUBMISSION_JSON_NAME
        json_copy.write_bytes((run_root / "candidates" / f"F_official_20261016.json").read_bytes())
        if sha256_file(json_copy) != derive["json_sha256"]:
            raise StateError("prepare-only copy sha mismatch")
        manifest = _delivery_manifest(run_root, closure, None)
        manifest["status"] = "PREPARE_ONLY_DRAFT"
        write_json(target / "delivery_manifest_20261016.json", manifest)
        sums = "".join(f"{sha256_file(target / name)}  {name}\n"
                       for name in (SUBMISSION_JSON_NAME, "delivery_manifest_20261016.json"))
        (target / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")
        write_stage_state(run_root, "delivery", "PREPARED_ONLY",
                          {"target": str(target), "manifest_sha256": manifest["manifest_sha256"]})
        return {"mode": "prepare_only", "target": str(target), "manifest_sha256": manifest["manifest_sha256"],
                "closure": closure}

    if g1_path is None:
        raise InputError("final packaging requires --g1 <signed signoff>")
    validation = validate_g1_signoff(run_root, g1_path)
    g1_sha = validation["signoff_sha256"]

    target = delivery_dir / "submission_ready_20261016"
    if target.exists():
        raise StateError(f"submission_ready already exists: {target}")
    ensure_dir(target)
    derive = read_json(run_root / "candidates" / "derive_receipt_20261016.json")
    json_copy = target / SUBMISSION_JSON_NAME
    json_copy.write_bytes((run_root / "candidates" / f"F_official_20261016.json").read_bytes())
    if sha256_file(json_copy) != derive["json_sha256"]:
        raise StateError("submission copy sha mismatch")

    manifest = _delivery_manifest(run_root, closure, g1_sha)
    manifest["status"] = "READY_FOR_USER_UPLOAD"
    write_json(target / "delivery_manifest_20261016.json", manifest)

    readme = f"""# F_official 提交包（{utc_now()}）

上传文件：`{SUBMISSION_JSON_NAME}`（SHA256 `{derive['json_sha256']}`）。
判据：`int((YN三seed均值 + old_visual_score)/2 >= {THRESHOLD_DECIMAL})`，判有火 {derive['positive']} / 无火 {derive['negative']}（共 5313）。

- 任意新图片的离线运行：使用原完整 F 包入口（见 `delivery_manifest_20261016.json` 的
  `model_pack.offline_run`）；本目录不含模型权重，权重在原包目录（逻辑 SHA
  `{closure['pack_logical_sha256']}`，28 成员逐一校验通过）。
- 本包由 CPU 只读组包生成，未重跑任何 GPU 推理；上传动作由用户执行。
"""
    (target / "README_20261016.md").write_text(readme, encoding="utf-8")

    sums = "".join(f"{sha256_file(target / name)}  {name}\n"
                   for name in (SUBMISSION_JSON_NAME, "delivery_manifest_20261016.json", "README_20261016.md"))
    (target / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")

    write_stage_state(run_root, "delivery", "READY_FOR_USER_UPLOAD",
                      {"target": str(target), "json_sha256": derive["json_sha256"], "g1_sha256": g1_sha})
    return {"mode": "final", "target": str(target), "json_sha256": derive["json_sha256"],
            "submission_json": str(json_copy), "g1_sha256": g1_sha, "closure": closure}
