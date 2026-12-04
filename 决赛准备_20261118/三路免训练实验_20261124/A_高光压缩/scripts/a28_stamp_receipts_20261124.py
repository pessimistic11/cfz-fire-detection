"""A28: stamp the three run receipts with the dependency set and the saturation caveat.

The task book requires each run receipt to bind weights, dependencies, source and
preprocessing. Weights, code and per-image hashes are already in the receipts; this
adds the exact library versions used and records the known loss of detail in truly
saturated regions.
"""
import json
import sys
from pathlib import Path

A_ROOT = Path("F:/AI/决赛准备_20261118/三路免训练实验_20261124/A_高光压缩")
OUT = A_ROOT / "out"
RECEIPTS = ["A_压光回执_d284_20261124.json", "A_压光回执_ind49_20261124.json",
            "A_新组运行回执_20261124.json", "A_先导复现回执_20261124.json"]

SATURATION_NOTE = (
    "Pixels with Y>200 are scaled by Y'/Y, so a channel that was clipped at 255 receives no "
    "new information: the tone map compresses dynamic range rather than restoring detail. "
    "In truly saturated regions the original texture is already lost and stays lost; the "
    "rule can only change how the model sees the remaining gradient.")


def main():
    dependencies = {"python": sys.version.split()[0]}
    for name in ("torch", "transformers", "PIL", "numpy", "safetensors", "tokenizers",
                 "huggingface_hub"):
        try:
            module = __import__(name)
            dependencies[name] = getattr(module, "__version__", "unknown")
        except Exception as error:  # pragma: no cover
            dependencies[name] = f"unavailable: {error}"
    dependencies["opencv"] = ("not installed in the inference environment; "
                              "cv2.COLOR_RGB2GRAY reproduced by validated 15-bit integer formula")
    import torch
    if torch.cuda.is_available():
        dependencies["cuda"] = torch.version.cuda
        dependencies["gpu"] = torch.cuda.get_device_name(0)

    stamped = []
    for name in RECEIPTS:
        path = OUT / name
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["environment"] = dependencies
        payload["preprocessing"] = ("EXIF transpose -> RGB -> gray Y (OpenCV 15-bit exact) -> "
                                    "Y>200 compressed to 200+0.4*(Y-200) -> save lossless PNG")
        payload["saturation_caveat"] = SATURATION_NOTE
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        stamped.append(name)
    print(json.dumps({"stamped": stamped, "dependencies": dependencies}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
