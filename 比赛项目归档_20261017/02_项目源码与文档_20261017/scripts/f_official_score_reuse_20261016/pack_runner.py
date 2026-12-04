# -*- coding: utf-8 -*-
"""Isolated pack-only runner for the F_official task.

Executed as a plain script with ``PYTHONPATH=<pack>/code`` (and NO repository root on the
path), so every ``scripts.*`` import provably resolves to the original pack copy. Records
the actual imported ``__file__`` paths in every receipt.

Modes:
  verify        -- original ``predict.load_pack`` full pack verification
  yn            -- original ``detector.score_images`` one worker pass
  pixels        -- original ``detector_worker._named_pil_sources`` decoded-pixel fingerprints
Run: python pack_runner.py --mode <mode> --spec <spec.json> --receipt <receipt.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def module_files() -> dict:
    import scripts.f1_candidate_delivery_20261007.predict as predict_mod
    import scripts.f1_candidate_delivery_20261007.detector as detector_mod
    import scripts.metric_advancement_20261002.detector_worker as worker_mod
    import scripts.metric_advancement_20261002.protocol as protocol_mod
    import scripts.f1_candidate_delivery_20261007.common as fcommon_mod
    return {
        "predict": str(Path(predict_mod.__file__).resolve()),
        "detector": str(Path(detector_mod.__file__).resolve()),
        "detector_worker": str(Path(worker_mod.__file__).resolve()),
        "protocol": str(Path(protocol_mod.__file__).resolve()),
        "f1_common": str(Path(fcommon_mod.__file__).resolve()),
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "sys_path_head": [p for p in sys.path[:5]],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["verify", "yn", "pixels"])
    parser.add_argument("--spec", required=True)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    receipt_path = Path(args.receipt)
    if receipt_path.exists():
        raise SystemExit(f"refusing to overwrite receipt: {receipt_path}")
    started = time.perf_counter()

    if args.mode == "verify":
        import scripts.f1_candidate_delivery_20261007.predict as predict_mod

        manifest = predict_mod.load_pack(Path(spec["pack_dir"]))
        receipt = {
            "mode": "verify",
            "pass": True,
            "pack_sha256": manifest["pack_sha256"],
            "candidate": manifest["config"]["candidate"],
            "final_yn_seeds": [int(s) for s in manifest["config"]["FINAL_YN_seeds"]],
            "threshold_repr": str(manifest["config"]["threshold_repr"]),
            "member_count": len(manifest["members"]),
            "member_shas": {rel: info["sha256"] for rel, info in sorted(manifest["members"].items())},
            "module_files": module_files(),
            "seconds": time.perf_counter() - started,
        }
    elif args.mode == "yn":
        from scripts.f1_candidate_delivery_20261007.detector import score_images

        images = [Path(p) for p in spec["images"]]
        scores, rows = score_images(Path(spec["out_dir"]), Path(spec["last_pt"]), images,
                                    device=int(spec.get("device", 0)), task_id=str(spec["task_id"]))
        names = [Path(p).name for p in images]
        receipt = {
            "mode": "yn",
            "pass": True,
            "task_id": spec["task_id"],
            "n": len(rows),
            "names_sha256": hashlib.sha256(json.dumps(names, ensure_ascii=False).encode()).hexdigest(),
            "last_pt_sha256": sha256_file(spec["last_pt"]),
            "scores_raw_sha256": sha256_file(Path(spec["out_dir"]) / "scores_raw.csv"),
            "first_score_repr": rows[0][1] if rows else None,
            "last_score_repr": rows[-1][1] if rows else None,
            "module_files": module_files(),
            "seconds": time.perf_counter() - started,
        }
    else:  # pixels
        import numpy as np
        from scripts.metric_advancement_20261002.detector_worker import _named_pil_sources

        paths = [Path(p) for p in spec["images"]]
        images = _named_pil_sources(paths)
        table = []
        for path, image in zip(paths, images):
            array = np.asarray(image)
            fingerprint = hashlib.sha256(
                (f"{array.shape}|{array.dtype}|".encode() + array.tobytes())).hexdigest()
            table.append({
                "file_name": Path(path).name,
                "image_byte_sha256": sha256_file(path),
                "mode": image.mode,
                "width": int(array.shape[1]),
                "height": int(array.shape[0]),
                "decoded_pixel_sha256": fingerprint,
            })
        receipt = {
            "mode": "pixels",
            "pass": True,
            "count": len(table),
            "table": table,
            "module_files": module_files(),
            "seconds": time.perf_counter() - started,
        }

    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "mode": args.mode, "receipt": str(receipt_path)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
