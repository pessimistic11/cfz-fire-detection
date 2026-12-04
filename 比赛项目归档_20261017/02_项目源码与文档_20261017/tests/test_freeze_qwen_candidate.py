"""Test freeze_qwen_candidate: VLM freeze includes prompt + lora_path."""
import sys
import tempfile
from pathlib import Path
import yaml

sys.path.insert(0, ".")
from scripts.freeze_qwen_candidate import write_frozen, build_frozen


def test_build_frozen_includes_all_fields():
    f = build_frozen(
        name="qwen2vl_lora_v2",
        base_model="Qwen/Qwen2-VL-2B-Instruct",
        lora_path="/p/adapter",
        prompt="你是火灾审核员。",
        intended_use="blind eval",
        eval_pool="blind_val_v1_dev",
    )
    assert f["candidate"] == "qwen2vl_lora_v2"
    assert f["mode"] == "qwen2_vl"
    assert f["base_model"] == "Qwen/Qwen2-VL-2B-Instruct"
    assert f["lora_path"] == "/p/adapter"
    assert f["device"] == "cuda:0"
    assert "你是火灾审核员" in f["prompt"]
    assert f["intended_use"] == "blind eval"
    assert f["eval_pool"] == "blind_val_v1_dev"
    assert "frozen_at" in f


def test_write_frozen_filename_and_no_overwrite():
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        f1 = write_frozen(out_dir, build_frozen("v1", "Qwen/Qwen2-VL-2B-Instruct",
                                                 None, "p", "x", "blind_val_v1_dev"))
        f2 = write_frozen(out_dir, build_frozen("v1", "Qwen/Qwen2-VL-2B-Instruct",
                                                 None, "p", "x", "blind_val_v1_dev"))
    assert f1 != f2
    assert "_v2" in f2.name
    # Filename format: YYYYMMDD_HHMMSS_<name>.yaml
    assert f1.name.endswith("_v1.yaml")
    # Prefix is 15 chars (8 date + 1 _ + 6 time) before `_v1.yaml`.
    prefix_len = len(f1.name) - len("_v1.yaml")
    assert prefix_len == 15
    assert f1.name[:8].isdigit()
    assert f1.name[8] == "_"
    assert f1.name[9:15].isdigit()


def test_lora_path_none_serialization():
    f = build_frozen("v", "Qwen/Qwen2-VL-2B-Instruct",
                      lora_path=None, prompt="p", intended_use="x",
                      eval_pool="blind_val_v1_dev")
    with tempfile.TemporaryDirectory() as td:
        p = write_frozen(Path(td), f)
        d = yaml.safe_load(p.read_text())
    assert d["lora_path"] is None


if __name__ == "__main__":
    test_build_frozen_includes_all_fields()
    test_write_frozen_filename_and_no_overwrite()
    test_lora_path_none_serialization()
    print("all tests passed")