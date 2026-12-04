import json
import zipfile
from pathlib import Path

from scripts.verify_cloud_qwen_mixed_bundle import REQUIRED_MEMBERS, verify_bundle


def make_bundle(path: Path, *, crlf: bool = False) -> None:
    records = [
        {"file_name": f"{index}.jpg", "label": index % 2, "source": "official_train"}
        for index in range(880)
    ] + [
        {"file_name": f"images/{index}.jpg", "label": index % 2, "source": "indoor"}
        for index in range(512)
    ]
    with zipfile.ZipFile(path, "w") as archive:
        for name in REQUIRED_MEMBERS:
            if name.endswith("manifest.jsonl"):
                payload = "\n".join(json.dumps(row) for row in records) + "\n"
            elif name.endswith("fire_yolo_val/manifest.csv"):
                payload = "file_name,label,split\n" + "".join(f"{index}.jpg,{index % 2},val\n" for index in range(220))
            elif name.endswith(".sh"):
                payload = "#!/usr/bin/env bash\r\ntrue\r\n" if crlf else "#!/usr/bin/env bash\ntrue\n"
            else:
                payload = "placeholder\n"
            archive.writestr(name, payload)
        for index in range(880):
            archive.writestr(f"data/fire_yolo/images/train/{index}.jpg", b"x")
        for index in range(220):
            archive.writestr(f"data/fire_yolo/images/val/{index}.jpg", b"x")
        for index in range(512):
            archive.writestr(f"data/indoor_v2_20260810/train/images/{index}.jpg", b"x")


def test_verify_bundle_accepts_complete_bundle(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle.zip"
    make_bundle(bundle)
    result = verify_bundle(bundle)
    assert result["ok"] is True
    assert result["training_records"] == 1392


def test_verify_bundle_rejects_crlf_shell(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle.zip"
    make_bundle(bundle, crlf=True)
    result = verify_bundle(bundle)
    assert result["ok"] is False
    assert any(error.startswith("crlf_shell:") for error in result["errors"])
