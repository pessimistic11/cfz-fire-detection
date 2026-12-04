"""Run with python -B -m scripts.image_classifier_20261001.cli --help."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import read_json, write_json


def predict(bundle, model_dir, images, output, device, batch=8, model_package=None, deadline=None):
    from .bundle import verify_bundle
    from .common import complete_stage, new_stage, protocol_hash, sha256, verified_stage
    from .evaluation import record_scores
    from .features import encode, load_encoder
    from scripts.school_selection.official_json import validate_submission, write_submission
    import numpy as np
    if model_package is not None:
        verified_stage(model_package)
        bundle = model_dir = Path(model_package)
    else:
        verify_bundle(bundle)
        verified_stage(model_dir)
    config = read_json(Path(bundle)/"protocol.json")
    head = read_json(Path(model_dir)/"head.json")
    if head["protocol_hash"] != protocol_hash(config) or head["encoder_sha256"] != sha256(Path(bundle)/"model/model.safetensors"):
        raise ValueError("final model input hashes mismatch")
    images = Path(images)
    paths = [images] if images.is_file() else sorted(p for p in images.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
    if not paths or len({p.name for p in paths}) != len(paths):
        raise ValueError("nonempty images with unique filenames required")
    stage = new_stage(output)
    encoder = load_encoder(Path(bundle)/"model", device)
    vectors, performance = encode(paths, encoder, device, config["preprocessing"], batch, deadline)
    scores = record_scores(vectors, head)
    labels = {path.name: int(score >= head["threshold"]) for path, score in zip(paths, scores)}
    validate_submission(labels, [p.name for p in paths])
    write_submission(stage/"submission.json", labels)
    with (stage/"predictions.jsonl").open("w", encoding="utf-8") as handle:
        for path, score in zip(paths, scores):
            handle.write(json.dumps({"file_name": path.name, "score": float(score), "threshold": head["threshold"], "final_label": labels[path.name], "decision_authority": "DINO_image_classifier_candidate", "bbox": None})+"\n")
    # Verify batching and a fresh encoder load using actual inputs.
    check_paths = paths[:min(8, len(paths))]
    del encoder
    encoder = load_encoder(Path(bundle)/"model", device)
    singles, _ = encode(check_paths, encoder, device, config["preprocessing"], 1, deadline)
    single_scores = record_scores(singles, head)
    batch_scores = scores[:len(check_paths)]
    checks = {"sample_n": len(check_paths), "max_abs_score_difference": float(np.max(np.abs(single_scores-batch_scores))),
              "labels_identical": bool(np.array_equal(single_scores >= head["threshold"], batch_scores >= head["threshold"])),
              "score_tolerance": 1e-5, "model_reloaded": True}
    checks["passed"] = checks["labels_identical"] and checks["max_abs_score_difference"] <= 1e-5
    write_json(stage/"inference_checks.json", checks)
    write_json(stage/"performance.json", performance)
    if not checks["passed"]:
        raise ValueError("single/batch/reload inference check failed")
    complete_stage(stage, {"head": sha256(Path(model_dir)/"head.json"), "input_images": {p.name: sha256(p) for p in paths}})
    return {"images": len(paths), "submission": str(stage/"submission.json"), "inference_checks": checks}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    q = sub.add_parser("download-model"); q.add_argument("--output", type=Path, required=True)
    q = sub.add_parser("prepare"); q.add_argument("--project", type=Path, default=Path.cwd()); q.add_argument("--model-dir", type=Path, required=True); q.add_argument("--output", type=Path, required=True)
    q = sub.add_parser("verify"); q.add_argument("--bundle", type=Path, required=True)
    q = sub.add_parser("pack"); q.add_argument("--bundle", type=Path, required=True); q.add_argument("--archive", type=Path, required=True)
    q = sub.add_parser("unpack"); q.add_argument("--archive", type=Path, required=True); q.add_argument("--output", type=Path, required=True)
    q = sub.add_parser("extract"); q.add_argument("--bundle", type=Path, required=True); q.add_argument("--output", type=Path, required=True); q.add_argument("--device", default="cuda:0"); q.add_argument("--deadline", type=float)
    q = sub.add_parser("evaluate"); q.add_argument("--bundle", type=Path, required=True); q.add_argument("--features", type=Path, required=True); q.add_argument("--output", type=Path, required=True)
    q = sub.add_parser("fit-final"); q.add_argument("--bundle", type=Path, required=True); q.add_argument("--features", type=Path, required=True); q.add_argument("--evaluation", type=Path, required=True); q.add_argument("--output", type=Path, required=True)
    q = sub.add_parser("predict"); q.add_argument("--model-package", type=Path); q.add_argument("--bundle", type=Path); q.add_argument("--model-dir", type=Path); q.add_argument("--images", type=Path, required=True); q.add_argument("--output", type=Path, required=True); q.add_argument("--device", default="cuda:0")
    q = sub.add_parser("verify-results"); q.add_argument("--bundle", type=Path, required=True); q.add_argument("--results", type=Path, required=True); q.add_argument("--output", type=Path, required=True)
    return p


def main():
    args = parser().parse_args()
    if args.stage == "download-model":
        from .bundle import download_model
        result = download_model(args.output)
    elif args.stage == "prepare":
        from .bundle import prepare
        result = prepare(args.project, args.model_dir, args.output)
    elif args.stage == "verify":
        from .bundle import verify_bundle
        result = verify_bundle(args.bundle)
    elif args.stage == "pack":
        from .bundle import pack_bundle
        result = pack_bundle(args.bundle, args.archive)
    elif args.stage == "unpack":
        from .bundle import unpack_bundle
        result = unpack_bundle(args.archive, args.output)
    elif args.stage == "extract":
        from .features import extract
        result = extract(args.bundle, args.output, args.device, args.deadline)
    elif args.stage == "evaluate":
        from .evaluation import evaluate
        result = evaluate(args.bundle, args.features, args.output)
    elif args.stage == "fit-final":
        from .evaluation import fit_final
        result = fit_final(args.bundle, args.features, args.evaluation, args.output)
    elif args.stage == "predict":
        if args.model_package is None and (args.bundle is None or args.model_dir is None):
            raise ValueError("provide --model-package, or legacy --bundle and --model-dir")
        result = predict(args.bundle, args.model_dir, args.images, args.output, args.device, model_package=args.model_package)
    elif args.stage == "verify-results":
        from .verify_results import verify_results
        result = verify_results(args.bundle, args.results, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
