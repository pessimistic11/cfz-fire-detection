"""TDD for scripts/qwen2vl_lora_train_npu_smoke.py.

Project rule: tests must NOT depend on torch/ultralytics (inject mocks / pure-fn).
The smoke trainer is structured so that every bit of logic that CAN be tested
without a GPU lives at module scope as a pure function:

  * label_to_target_text           (pure)
  * load_manifest                  (pure I/O)
  * build_collator (...)           (returns a closure; masking math is pure)
  * pick_device (requested, torch) (torch is injected — we pass a fake)
  * cast_batch_dtype (...)         (torch is injected — we pass a fake)

We re-use the same stubbing trick the v2 trainer tests use: register a fake
`torch` module in sys.modules so `import torch` inside the trainer resolves to
our double, which records calls and hands back lightweight stand-ins.
"""
import json
import sys
from pathlib import Path
from types import ModuleType

# --- stub torch BEFORE importing the trainer ---------------------------------
# The trainer does `import torch as _torch` lazily inside build_collator, and
# `import torch` at the top of _import_torch() (called inside main()). Registering
# a fake module lets those imports succeed without a real torch install.
_stub_torch = ModuleType("torch")


class _StubTensor:
    """Minimal tensor stand-in supporting the 2-3 ops build_collator uses:
    torch.tensor(list, dtype=...) and dtype/is_floating_point/to for cast test."""
    def __init__(self, data, dtype=None):
        self.data = data
        self.dtype = dtype
        self._is_fp = bool(dtype)  # in our tests we only need the attr to exist

    def is_floating_point(self):
        return self._is_fp

    def to(self, device=None, dtype=None):
        return _StubTensor(self.data, dtype if dtype is not None else self.dtype)

    def __repr__(self):
        return f"_StubTensor({self.data}, dtype={self.dtype})"


class _StubDtype:
    def __repr__(self):
        return "torch.bfloat16"


def _stub_tensor(data, dtype=None):
    if isinstance(data, list):
        return _StubTensor(data, dtype)
    return data


_stub_torch.Tensor = _StubTensor
_stub_torch.bfloat16 = _StubDtype()
_stub_torch.long = _StubDtype()
_stub_torch.tensor = staticmethod(_stub_tensor)
_stub_torch.no_grad = lambda: __import__("contextlib").nullcontext()
# Provide npu submodule pick_device checks.
_stub_npu = ModuleType("torch.npu")
_stub_npu.is_available = lambda: True
_stub_torch.npu = _stub_npu

sys.modules["torch"] = _stub_torch

# Now safe to import the trainer module functions we want to unit-test.
from scripts.qwen2vl_lora_train_npu_smoke import (  # noqa: E402
    build_collator, label_to_target_text, load_manifest, load_rgb_image, pick_device,
    SOURCE_TO_IMAGE_DIR,
)


# ---------------------------------------------------------------------------
# Pure logic
# ---------------------------------------------------------------------------

def test_label_to_target_text_maps_yes_no():
    assert label_to_target_text(1) == "YES"
    assert label_to_target_text(0) == "NO"


def test_load_manifest_reads_jsonl_and_skips_blank(tmp_path: Path):
    f = tmp_path / "m.jsonl"
    f.write_text(
        json.dumps({"file_name": "a.jpg", "label": 1}) + "\n"
        "\n"  # blank line must be skipped
        + json.dumps({"file_name": "b.jpg", "label": 0}) + "\n",
        encoding="utf-8",
    )
    rows = load_manifest(f)
    assert [r["file_name"] for r in rows] == ["a.jpg", "b.jpg"]
    assert [r["label"] for r in rows] == [1, 0]


def test_load_rgb_image_eagerly_converts_and_closes_source(tmp_path: Path):
    from PIL import Image

    path = tmp_path / "gray.png"
    Image.new("L", (3, 2), color=127).save(path)

    loaded = load_rgb_image(path)

    assert loaded.mode == "RGB"
    assert loaded.size == (3, 2)
    path.unlink()


def test_source_map_contains_fire_yolo_train():
    # Keeps path with v2 manifest sources working unchanged.
    assert "fire_yolo_train" in SOURCE_TO_IMAGE_DIR


# ---------------------------------------------------------------------------
# Collator masking (mirrors v2 tests) — uses stubbed torch.
# ---------------------------------------------------------------------------

class _FakeTok:
    pad_token_id = 0


def _proc():
    return type("P", (), {"tokenizer": _FakeTok()})()


def test_mask_prompt_marks_prefix_minus100():
    collate, _ = build_collator(_proc(), mask_prompt=True, target_len=3)
    inputs = {"input_ids": [[101, 102, 103, 201, 202, 203]] * 2,
              "attention_mask": [[1] * 6] * 2}
    out = collate(inputs)
    labels = out["labels"][0]
    assert labels[:3].data if hasattr(labels[0], "data") else labels[:3] == [-100, -100, -100]
    real = [x.data if hasattr(x, "data") else x for x in labels[3:]]
    assert real == [201, 202, 203]


def test_target_len_zero_disables_masking():
    collate, _ = build_collator(_proc(), mask_prompt=True, target_len=0)
    inputs = {"input_ids": [[101, 102, 103]], "attention_mask": [[1, 1, 1]]}
    labels = collate(inputs)["labels"][0]
    got = [x.data if hasattr(x, "data") else x for x in labels]
    assert got == [101, 102, 103]


def test_pad_token_always_masked():
    class Tok:
        pad_token_id = 99
    proc = type("P", (), {"tokenizer": Tok()})()
    collate, _ = build_collator(proc, mask_prompt=False, target_len=0)
    inputs = {"input_ids": [[101, 99, 99]], "attention_mask": [[1, 1, 1]]}
    labels = collate(inputs)["labels"][0]
    got = [x.data if hasattr(x, "data") else x for x in labels]
    assert got == [101, -100, -100]


# ---------------------------------------------------------------------------
# pick_device with a fake torch (dependency-injected).
# ---------------------------------------------------------------------------

class _NpuTorch:
    """torch double that reports npu available."""
    class npu:
        @staticmethod
        def is_available():
            return True

    def __init__(self):
        pass

    bfloat16 = _StubDtype()
    long = _StubDtype()


def _make_cuda_module(is_avail: bool) -> ModuleType:
    m = ModuleType("torch.cuda")
    m.is_available = lambda: is_avail  # module-level function, no self binding
    return m


_stub_torch_fix = _make_cuda_module  # alias used by test classes


def test_pick_device_auto_selects_npu_when_available():
    assert pick_device("auto", _NpuTorch()) == "npu:0"


def test_pick_device_explicit_request_passed_through():
    assert pick_device("npu:3", _NpuTorch()) == "npu:3"


class _CpuOnlyTorch:
    class npu:
        @staticmethod
        def is_available():
            return False

    cuda = _make_cuda_module(False)
    bfloat16 = _StubDtype()
    long = _StubDtype()


def test_pick_device_falls_back_to_cpu():
    assert pick_device("auto", _CpuOnlyTorch()) == "cpu"
