"""Build the deterministic one-time upload bundle for the restricted OSS bridge."""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


BUNDLE_FILES = (
    "README_OSS_BRIDGE.md",
    "README_ASCEND910B.md",
    "requirements-train-ascend-smoke.txt",
    "scripts/cloud/oss_bridge_protocol.py",
    "scripts/cloud/oss_restricted_bridge.py",
    "scripts/cloud/ascend910b_env_probe.py",
    "scripts/cloud/run_ascend910b_smoke.sh",
    "scripts/qwen2vl_lora_train_npu_smoke.py",
    "data/npu_smoke/smoke_manifest.jsonl",
    "data/npu_smoke/images/0ceaac62c19eb77b75d3d34475d3615e_07580.jpg",
    "data/npu_smoke/images/20250526_firesmoke_00021.jpg",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_bundle(repo_root: Path, output_zip: Path) -> dict:
    repo_root = repo_root.resolve()
    output_zip = output_zip.resolve()
    payloads: list[tuple[str, bytes]] = []
    members: list[dict] = []
    for relative in BUNDLE_FILES:
        path = repo_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"required bridge bundle member is missing: {path}")
        data = path.read_bytes()
        payloads.append((relative, data))
        members.append({"path": relative, "bytes": len(data), "sha256": sha256_bytes(data)})
    manifest = {
        "schema_version": 1,
        "purpose": "restricted_oss_bridge_for_ascend910b_smoke",
        "arbitrary_shell_enabled": False,
        "credentials_included": False,
        "model_weights_included": False,
        "formal_training_data_included": False,
        "allowed_actions": [
            "status",
            "run_smoke",
            "tail_log",
            "list_artifacts",
            "stop_own_job",
            "shutdown_bridge",
        ],
        "members": members,
    }
    manifest_data = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    payloads.append(("BUNDLE_MANIFEST.json", manifest_data))

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for relative, data in payloads:
            info = zipfile.ZipInfo(relative, date_time=(2026, 8, 14, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o755 if relative.endswith(".sh") else 0o644) << 16
            archive.writestr(info, data)
    archive_data = output_zip.read_bytes()
    return {
        "ok": True,
        "path": str(output_zip),
        "bytes": len(archive_data),
        "sha256": sha256_bytes(archive_data),
        "member_count": len(payloads),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dist/aihuanxin_oss_restricted_bridge_20260814.zip"),
    )
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else args.repo_root / args.output
    print(json.dumps(build_bundle(args.repo_root, output), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
