import zipfile
from pathlib import Path

from scripts.n5_build_4090_bundle import make_zip


def test_zip_has_single_bundle_root(tmp_path):
    bundle = tmp_path / "n5_4090_bundle"
    (bundle / "scripts").mkdir(parents=True)
    (bundle / "scripts" / "runner.py").write_text("ok", encoding="utf-8")
    target = tmp_path / "bundle.zip"
    result = make_zip(bundle, target)
    assert result["bytes"] > 0
    with zipfile.ZipFile(target) as archive:
        assert archive.namelist() == ["n5_4090_bundle/scripts/runner.py"]
