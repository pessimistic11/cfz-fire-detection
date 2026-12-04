"""Budgeted NVIDIA runner: environment proof, smoke, frozen extraction and nested evaluation."""
from __future__ import annotations

import argparse
import importlib.metadata
import platform
import subprocess
import time
from pathlib import Path

from .common import complete_stage, new_stage, read_csv, read_json, sha256, verified_stage, write_json


def require_time(deadline, phase_seconds, reserve=2400):
    if deadline-time.time() < phase_seconds+reserve:
        raise TimeoutError("insufficient budget for next phase plus recovery reserve")


def run(bundle, output, budget_started):
    import numpy as np
    import torch
    from .bundle import verify_bundle
    from .evaluation import evaluate, fit_final
    from .features import encode, extract, load_encoder
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    verify_bundle(bundle)
    output.mkdir(parents=True, exist_ok=True)
    config = read_json(bundle/"protocol.json")
    deadline = budget_started+config["budget_seconds"]
    write_json(output/"budget.json", {"started_epoch": budget_started, "deadline_epoch": deadline, "seconds": config["budget_seconds"], "includes_setup_and_upload": True})
    try:
        require_time(deadline, 1200)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for formal cloud extraction")
        expected = {"torch": "2.7.1+cu118", "torchvision": "0.22.1+cu118", "transformers": "4.53.3", "huggingface-hub": "0.34.4",
                    "safetensors": "0.5.3", "numpy": "1.26.4", "scipy": "1.13.1", "scikit-learn": "1.5.2", "Pillow": "11.3.0"}
        actual = {p: importlib.metadata.version(p) for p in expected}
        if any(actual[p] != v for p, v in expected.items()) or platform.python_version_tuple()[:2] != ("3", "11"):
            raise RuntimeError("cloud environment differs from pinned requirements")
        subprocess.run([__import__("sys").executable, "-m", "pip", "check"], check=True)
        subprocess.run([__import__("sys").executable, "-m", "pip", "freeze"], stdout=(output/"requirements.freeze.txt").open("w"), check=True)
        gpu = torch.cuda.get_device_properties(0)
        if gpu.total_memory < 8 * 1024**3:
            raise RuntimeError("GPU must expose at least 8 GiB VRAM")
        device = "cuda:0"
        environment = {"python": platform.python_version(), "packages": actual, "cuda": torch.version.cuda, "gpu": gpu.name, "vram_bytes": gpu.total_memory,
                       "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).strip(), "gpu_model_not_restricted_to_4090": True}
        write_json(output/"environment.json", environment)
        members = read_json(bundle/"image_manifest.json")
        samples = sorted(members, key=lambda r: (r["label"], r["file_name"]))[:4]+sorted(members, key=lambda r: (-r["label"], r["file_name"]))[:4]
        paths = [bundle/r["bundle_path"] for r in samples]
        smoke_dir = output/"smoke"
        if (smoke_dir/"complete.json").exists():
            verified_stage(smoke_dir, {"model": sha256(bundle/"model/model.safetensors"), "protocol": sha256(bundle/"protocol.json"),
                                       "manifest": sha256(bundle/"image_manifest.json")})
            smoke = read_json(smoke_dir/"smoke.json")
        else:
            new_stage(smoke_dir)
            model = load_encoder(bundle/"model", device)
            vectors, performance = encode(paths, model, device, config["preprocessing"])
            singles, _ = encode(paths, model, device, config["preprocessing"], 1)
            diff = float(np.max(np.abs(vectors-singles)))
            smoke = {"samples": len(paths), "finite": bool(np.isfinite(vectors).all()), "shape": list(vectors.shape), "max_batch_single_feature_difference": diff,
                     "performance": performance, "estimated_full_seconds": performance["seconds"]*1100/len(paths), "passed": bool(diff <= 1e-3)}
            write_json(smoke_dir/"smoke.json", smoke)
            if not smoke["passed"]:
                raise ValueError("real CUDA smoke failed")
            del model
            torch.cuda.empty_cache()
            complete_stage(smoke_dir, {"model": sha256(bundle/"model/model.safetensors"), "protocol": sha256(bundle/"protocol.json"),
                                      "manifest": sha256(bundle/"image_manifest.json")})
        estimate = max(60, smoke["estimated_full_seconds"]*1.5)
        if estimate > 3600:
            raise TimeoutError("measured extraction exceeds one-hour feature budget")
        require_time(deadline, estimate+2400)
        extract(bundle, output/"features", device, min(time.time()+3600, deadline-2400))
        require_time(deadline, 2400)
        result = evaluate(bundle, output/"features", output/"evaluation")
        if result["metric_gates_pass"]:
            require_time(deadline, 2400)
            fit_final(bundle, output/"features", output/"evaluation", output/"final")
            from .cli import predict
            from .bundle import export_candidate
            export_candidate(bundle, output/"final", output/"candidate_package")
            if (output/"final_inference/complete.json").exists():
                verified_stage(output/"final_inference")
                check = {"inference_checks": read_json(output/"final_inference/inference_checks.json")}
            else:
                check = predict(None, None, bundle/"images", output/"final_inference", device,
                                model_package=output/"candidate_package", deadline=deadline-2400)
            result["inference_checks_pass"] = check["inference_checks"]["passed"]
            result["verdict"] = "FREEZE_INDEPENDENT_CANDIDATE_KEEP_N3_DEFAULT" if result["inference_checks_pass"] else "KEEP_N3_INFERENCE_FAILED"
        write_json(output/"final_verdict.json", result)
        write_json(output/"run_status.json", {"status": "completed", "gpu_seconds_used": time.time()-budget_started, "remaining_seconds": deadline-time.time(), "default_model": "N3"})
        return result
    except Exception as exc:
        write_json(output/"run_status.json", {"status": "stopped", "type": type(exc).__name__, "message": str(exc), "gpu_seconds_used": time.time()-budget_started})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--budget-started", type=float, required=True)
    a = p.parse_args()
    run(a.bundle, a.output, a.budget_started)


if __name__ == "__main__":
    main()
