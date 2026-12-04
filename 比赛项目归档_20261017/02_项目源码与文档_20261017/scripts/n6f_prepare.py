#!/usr/bin/env python3
"""N6.F 本地准备：从 n5 包派生多 seed 融合执行包（20 折补训 + 融合裁决入口）。

协议：docs/coordination/N6F多模型融合训练计划.md（2026-08-30 起草，待用户批准）。
产物：dist/n6f_4090_20260830/n6f_4090_bundle(.zip)
  - 4 份 seed 变体配置（N5.H/N5.R × seed 20260721/20260722）
  - n6f_cloud_runner.py（n5 runner 的最小补丁：扩展候选表 + H 清单前缀匹配）
  - 重建 bundle_manifest.json，本地 verify 可通过

用法：python scripts/n6f_prepare.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
BASE = PROJECT / "dist" / "n5_4090_20260827" / "n5_4090_bundle"
OUT = PROJECT / "dist" / "n6f_4090_20260830"
BUNDLE = OUT / "n6f_4090_bundle"

NEW_CANDIDATES = {
    "N5.H21": ("n5_h.json", 20260721),
    "N5.H22": ("n5_h.json", 20260722),
    "N5.R21": ("n5_r.json", 20260721),
    "N5.R22": ("n5_r.json", 20260722),
}

NOTES = """# N6.F RTX 4090 执行说明（九模型等权融合补 seed）

协议：docs/coordination/N6F多模型融合训练计划.md（2026-08-30 冻结，待用户批准后执行）。
本包补训 20 折：N5.H 与 N5.R 在 seed 20260721/20260722 下的五折 OOF。
配置与 N5 完全一致（H=官方负例确定性重复清单；R=960 分辨率），仅 seed 不同。

## 验包与训练（每候选独立输出根，按顺序执行，单折可续跑）

```bash
python scripts/n6f_cloud_runner.py --bundle-root . --output-root /root/work/n6f_runs/h21 --candidate N5.H21 --stage verify
python scripts/n6f_cloud_runner.py --bundle-root . --output-root /root/work/n6f_runs/h21 --candidate N5.H21 --stage all
python scripts/n6f_cloud_runner.py --bundle-root . --output-root /root/work/n6f_runs/h22 --candidate N5.H22 --stage all
python scripts/n6f_cloud_runner.py --bundle-root . --output-root /root/work/n6f_runs/r21 --candidate N5.R21 --stage all
python scripts/n6f_cloud_runner.py --bundle-root . --output-root /root/work/n6f_runs/r22 --candidate N5.R22 --stage all
```

云端评估器的 screening 沿用旧规则，对 N6.F **不具权威性**；权威裁决在 20 折全部回收后由本地
九模型等权融合脚本按协议 §4 执行（F1>=0.894130 且 Recall>=0.940000 且 Specificity>=0.330508）。

## 回收

```bash
cd /root/work && tar -czf n6f_result.tar.gz n6f_runs && sha256sum n6f_result.tar.gz
```
"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def patch_runner(src_text: str) -> str:
    old_map = 'CANDIDATE_FILES = {"N5.0": "n5_0.json", "N5.H": "n5_h.json", "N5.R": "n5_r.json"}'
    new_map = ('CANDIDATE_FILES = {"N5.0": "n5_0.json", "N5.H": "n5_h.json", "N5.R": "n5_r.json",\n'
               '              "N5.H21": "n5_h_s21.json", "N5.H22": "n5_h_s22.json",\n'
               '              "N5.R21": "n5_r_s21.json", "N5.R22": "n5_r_s22.json"}')
    assert old_map in src_text, "candidate map anchor not found"
    text = src_text.replace(old_map, new_map)
    old_h = 'if candidate == "N5.H":'
    new_h = 'if candidate.startswith("N5.H"):'
    assert old_h in text, "H manifest anchor not found"
    text = text.replace(old_h, new_h)
    return text


def main() -> int:
    if not BASE.is_dir():
        raise SystemExit(f"base bundle missing: {BASE}")
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copytree(BASE, BUNDLE)

    for cand, (base_cfg, seed) in NEW_CANDIDATES.items():
        cfg = json.loads((BUNDLE / "configs" / base_cfg).read_text(encoding="utf-8"))
        cfg["seeds"] = [seed]
        cfg["candidate"] = f"{cand} (N6.F expansion member)"
        cfg["parent_protocol"] = "N6F_multi_model_equal_weight_fusion_20260830"
        config_name = NEW_CANDIDATES[cand][0].replace(".json", f"_s{str(seed)[-2:]}.json")
        assert config_name == f"n5_{'h' if 'H' in cand else 'r'}_s{str(seed)[-2:]}.json"
        (BUNDLE / "configs" / config_name).write_text(
            json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")

    runner_src = (BUNDLE / "scripts" / "n5_cloud_runner.py").read_text(encoding="utf-8")
    (BUNDLE / "scripts" / "n6f_cloud_runner.py").write_text(patch_runner(runner_src),
                                                            encoding="utf-8")
    (BUNDLE / "N6F_云端执行说明.md").write_text(NOTES, encoding="utf-8")

    records = []
    for path in sorted(p for p in BUNDLE.rglob("*") if p.is_file()
                       and p.name != "bundle_manifest.json"):
        records.append({"path": path.relative_to(BUNDLE).as_posix(),
                        "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    (BUNDLE / "bundle_manifest.json").write_text(json.dumps({
        "schema_version": 1, "kind": "n6f_multiseed_expansion_bundle",
        "file_count": len(records), "files": records,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    for cand in NEW_CANDIDATES:
        probe = f"n6f_cloud_runner.py --bundle-root . --output-root probe --candidate {cand} --stage verify"
        print(f"config ready: {cand}")
    zip_path = OUT / "n6f_4090_bundle.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(BUNDLE.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(BUNDLE).as_posix())
    print(f"bundle files={len(records)}")
    print(f"zip bytes={zip_path.stat().st_size} sha256={sha256_file(zip_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
