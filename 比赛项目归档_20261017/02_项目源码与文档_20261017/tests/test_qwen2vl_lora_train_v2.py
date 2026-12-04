import json
from types import SimpleNamespace
from pathlib import Path

import pytest

from scripts.qwen2vl_lora_train_v2 import (
    PROMPT_TEMPLATE,
    EvaluationGuard,
    build_collator,
    build_neftune_hook,
    build_progress_record,
    configure_image_processor_max_pixels,
    compute_eval_metrics,
    evaluate_model_records,
    label_to_target_text,
    load_manifest,
    precheck_training_records,
    _parse_source_roots,
)


def test_configure_image_processor_max_pixels_updates_active_size_limit():
    image_processor = SimpleNamespace(
        max_pixels=None,
        size={"longest_edge": 12_845_056, "shortest_edge": 3136},
    )

    configure_image_processor_max_pixels(image_processor, 51_200)

    assert image_processor.max_pixels == 51_200
    assert image_processor.size["longest_edge"] == 51_200


def test_configure_image_processor_max_pixels_rejects_non_positive_value():
    image_processor = SimpleNamespace(max_pixels=None, size={"longest_edge": 1})

    with pytest.raises(ValueError, match="max_pixels"):
        configure_image_processor_max_pixels(image_processor, 0)


def test_build_collator_supervises_last_non_pad_tokens_per_row():
    tokenizer = SimpleNamespace(pad_token_id=0)
    processor = SimpleNamespace(tokenizer=tokenizer)
    collate = build_collator(processor, mask_prompt=True, target_len=3)

    output = collate({
        "input_ids": [
            [101, 201, 202, 203, 0, 0],
            [101, 102, 103, 201, 202, 203],
        ],
    })

    assert output["labels"] == [
        [-100, 201, 202, 203, -100, -100],
        [-100, -100, -100, 201, 202, 203],
    ]


def test_neftune_hook_changes_only_training_outputs():
    class FakeNoise:
        def __init__(self):
            self.bounds = None

        def uniform_(self, low, high):
            self.bounds = (low, high)
            return self

    class FakeTorch:
        noise = FakeNoise()

        @classmethod
        def zeros_like(cls, output):
            return cls.noise

    class FakeOutput:
        shape = (1, 4, 8)

        def __add__(self, other):
            return (self, other)

    stats = {"applications": 0}
    hook = build_neftune_hook(FakeTorch, alpha=4.0, stats=stats)
    output = FakeOutput()

    assert hook(SimpleNamespace(training=False), (), output) is output
    changed = hook(SimpleNamespace(training=True), (), output)

    assert changed == (output, FakeTorch.noise)
    assert stats["applications"] == 1
    assert FakeTorch.noise.bounds == (-4.0 / (32 ** 0.5), 4.0 / (32 ** 0.5))


def test_build_progress_record_uses_real_step_loss():
    state = SimpleNamespace(global_step=3, epoch=0.75)

    record = build_progress_record(
        state,
        {"loss": 0.6251234, "learning_rate": 2e-5},
        wall_time=123456,
    )

    assert record == {
        "step": 3,
        "epoch": 0.75,
        "loss": 0.625123,
        "loss_key": "loss",
        "learning_rate": 2e-5,
        "wall": 123456,
    }


def test_build_progress_record_ignores_non_loss_logs():
    state = SimpleNamespace(global_step=3, epoch=None)

    assert build_progress_record(state, {"train_runtime": 1.2}, wall_time=123456) is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_build_progress_record_rejects_non_finite_loss(value):
    state = SimpleNamespace(global_step=1, epoch=0.1)

    with pytest.raises(FloatingPointError, match="非有限 loss"):
        build_progress_record(state, {"loss": value}, wall_time=123456)


def test_load_manifest_supports_csv_split_filter(tmp_path):
    manifest = tmp_path / "eval.csv"
    manifest.write_text(
        "file_name,label,category,split\n"
        "dev.jpg,1,small_far_fire,dev\n"
        "lock.jpg,0,clear_background,lockbox\n",
        encoding="utf-8",
    )

    records = load_manifest(manifest, filter_split="dev")

    assert records == [{
        "file_name": "dev.jpg",
        "label": 1,
        "category": "small_far_fire",
        "split": "dev",
    }]


@pytest.mark.parametrize(
    "file_name",
    [
        "../escape.jpg",
        "nested/../../escape.jpg",
        "/absolute.jpg",
        r"C:\\blind_val_v1\\image.jpg",
        r"..\\escape.jpg",
        r"\\server\\share\\image.jpg",
        "",
    ],
)
def test_load_manifest_rejects_non_relative_file_names(tmp_path, file_name):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"file_name": file_name, "label": 1}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="相对路径"):
        load_manifest(manifest)


def test_compute_eval_metrics_reports_positive_rate_and_categories():
    metrics = compute_eval_metrics([
        {"true_label": 1, "pred": 1, "category": "small_fire"},
        {"true_label": 1, "pred": 0, "category": "small_fire"},
        {"true_label": 0, "pred": 1, "category": "smoke"},
        {"true_label": 0, "pred": 0, "category": "smoke"},
    ])

    assert metrics["tp"] == metrics["fp"] == metrics["fn"] == metrics["tn"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["positive_rate"] == 0.5
    assert metrics["per_category"]["small_fire"]["recall"] == 0.5


@pytest.mark.parametrize(
    ("positive_rate", "expected"),
    [(0.01, "prediction_collapse_low_positive_rate"),
     (0.99, "prediction_collapse_high_positive_rate")],
)
def test_evaluation_guard_stops_prediction_collapse(positive_rate, expected):
    guard = EvaluationGuard(
        patience=2,
        min_delta=0.01,
        min_positive_rate=0.05,
        max_positive_rate=0.95,
    )

    reason = guard.update({"f1": 0.8, "positive_rate": positive_rate}, epoch=1)

    assert reason.startswith(expected)


def test_evaluation_guard_stops_after_no_improvement():
    guard = EvaluationGuard(
        patience=2,
        min_delta=0.01,
        min_positive_rate=0.05,
        max_positive_rate=0.95,
    )

    assert guard.update({"f1": 0.80, "positive_rate": 0.5}, epoch=1) is None
    assert guard.update({"f1": 0.805, "positive_rate": 0.5}, epoch=2) is None
    reason = guard.update({"f1": 0.79, "positive_rate": 0.5}, epoch=3)

    assert reason == "early_stop_no_f1_improvement:2_evaluations"
    assert guard.best_f1 == 0.805
    assert guard.best_epoch == 2
    assert guard.best_significant_f1 == 0.8
    assert guard.best_significant_epoch == 1


def test_evaluate_model_records_uses_eval_mode_and_restores_training(tmp_path, monkeypatch):
    import contextlib
    import sys
    from types import ModuleType

    fake_torch = ModuleType("torch")
    fake_torch.no_grad = contextlib.nullcontext
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    image_path = tmp_path / "sample.jpg"
    image_path.write_bytes(b"placeholder")

    class FakeBatch(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    class FakeTokenizer:
        @staticmethod
        def decode(tokens, skip_special_tokens=True):
            assert skip_special_tokens is True
            return "YES"

    class FakeProcessor:
        tokenizer = FakeTokenizer()

        @staticmethod
        def apply_chat_template(messages, tokenize, add_generation_prompt):
            assert tokenize is False
            assert add_generation_prompt is True
            return "prompt"

        def __call__(self, **kwargs):
            return FakeBatch(input_ids=SimpleNamespace(shape=(1, 2)))

    class FakeModel:
        training = True

        def eval(self):
            self.training = False

        def train(self):
            self.training = True

        def generate(self, **kwargs):
            assert self.training is False
            return [[10, 11, 12]]

    model = FakeModel()
    predictions = evaluate_model_records(
        model,
        FakeProcessor(),
        [{"file_name": "sample.jpg", "label": 1, "category": "small_fire"}],
        tmp_path,
        "cpu",
        8,
    )

    assert predictions[0]["pred"] == 1
    assert model.training is True


# ---------------------------------------------------------------------------
# --source-root CLI lookup (PLAN §1.5)
# ---------------------------------------------------------------------------


class _FakeDict(dict):
    """Minimal stand-in for torch.utils.data.Dataset — exposes only __init__ contracts."""
    pass


def _import_firevision_dataset():
    """Return the inner FireVisionDataset class without triggering torch import.

    The class lives inside main() so we read it via the module source file and
    exec only its definition, mirroring the production behaviour for a
    no-records stub.
    """
    import re as _re
    src = Path("scripts/qwen2vl_lora_train_v2.py").read_text(encoding="utf-8")
    match = _re.search(r"class FireVisionDataset\(torch\.utils\.data\.Dataset\):.*?(?=\n    def base_collate)", src, _re.DOTALL)
    assert match is not None, "FireVisionDataset class not found in source"
    class _DummySuper:
        class data:
            class Dataset:
                def __init__(self, *a, **kw): pass
                def __len__(self): return 0
                def __getitem__(self, i): raise IndexError
    class _T:
        class utils:
            class data:
                Dataset = _DummySuper.data.Dataset
    fake_torch = _T()
    ns: dict = {
        "torch": fake_torch,
        "Path": Path,
        "PROMPT_TEMPLATE": PROMPT_TEMPLATE,
        "label_to_target_text": label_to_target_text,
    }
    exec(match.group(0), ns)
    return ns["FireVisionDataset"]


def test_parse_source_roots_empty_inputs_return_empty_dict():
    assert _parse_source_roots(None) == {}
    assert _parse_source_roots([]) == {}


def test_parse_source_roots_accepts_repeated_key_value():
    parsed = _parse_source_roots(["official=/data/official", "indoor=/data/indoor"])
    assert parsed == {"official": "/data/official", "indoor": "/data/indoor"}


@pytest.mark.parametrize(
    ("arg", "match"),
    [
        ("no_equals_sign", "KEY=PATH"),
        ("=only_path", "KEY 不能为空"),
        ("only_key=", "PATH 不能为空"),
        ("", "KEY=PATH"),
    ],
)
def test_parse_source_roots_rejects_malformed(arg, match):
    with pytest.raises(Exception, match=match):
        _parse_source_roots([arg])


def test_firevision_dataset_strict_mode_raises_when_source_not_mapped(tmp_path):
    FireVisionDataset = _import_firevision_dataset()
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    (other_dir / "x.jpg").write_bytes(b"x")
    dataset = FireVisionDataset(
        records=[{"file_name": "x.jpg", "label": 1, "source": "unknown_pool"}],
        image_dir=tmp_path,
        source_map={"known_pool": str(other_dir)},
    )
    with pytest.raises(KeyError, match="unknown_pool"):
        dataset[0]


def test_firevision_dataset_strict_mode_uses_cli_map_and_does_not_fallback(tmp_path):
    FireVisionDataset = _import_firevision_dataset()
    fallback_dir = tmp_path / "fallback"
    fallback_dir.mkdir()
    mapped_dir = tmp_path / "mapped"
    mapped_dir.mkdir()
    (mapped_dir / "ok.jpg").write_bytes(b"ok")
    dataset = FireVisionDataset(
        records=[{"file_name": "ok.jpg", "label": 1, "source": "indoor"}],
        image_dir=fallback_dir,  # NOT the path the lookup should resolve to
        source_map={"indoor": str(mapped_dir)},
    )
    item = dataset[0]
    assert item["image_path"] == str(mapped_dir / "ok.jpg")


def test_firevision_dataset_default_mode_falls_back_to_image_dir(tmp_path):
    FireVisionDataset = _import_firevision_dataset()
    img = tmp_path / "lone.jpg"
    img.write_bytes(b"x")
    dataset = FireVisionDataset(
        records=[{"file_name": "lone.jpg", "label": 0, "source": ""}],
        image_dir=tmp_path,
        source_map={},  # strict=False
    )
    assert dataset[0]["image_path"] == str(img)


def test_firevision_dataset_has_no_builtin_source_map(tmp_path):
    """Only explicitly supplied source roots may resolve multi-source rows."""
    FireVisionDataset = _import_firevision_dataset()
    cli_dir = tmp_path / "cli_official"
    cli_dir.mkdir()
    (cli_dir / "a.jpg").write_bytes(b"a")
    dataset = FireVisionDataset(
        records=[{"file_name": "a.jpg", "label": 1, "source": "fire_yolo_train"}],
        image_dir=tmp_path,
        source_map={"fire_yolo_train": str(cli_dir)},
    )
    assert dataset[0]["image_path"] == str(cli_dir / "a.jpg")


def test_precheck_training_records_checks_every_file_before_sampling(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "present.jpg").write_bytes(b"x")
    records = [
        {"file_name": "present.jpg", "label": 1, "source": "official"},
        {"file_name": "missing.jpg", "label": 0, "source": "official"},
    ]

    with pytest.raises(ValueError, match="manifest.missing_file"):
        precheck_training_records(
            records,
            source_roots={"official": str(images)},
            images_dir=None,
        )


def test_parse_source_roots_rejects_duplicate_key():
    with pytest.raises(Exception, match="重复"):
        _parse_source_roots(["official=/one", "official=/two"])


def test_main_runs_multisource_precheck_before_model_imports():
    source = Path("scripts/qwen2vl_lora_train_v2.py").read_text(encoding="utf-8")
    main_source = source[source.index("def main("):]
    assert main_source.index("train_precheck = precheck_training_records") < main_source.index("    import torch\n")


def test_training_script_has_no_builtin_source_root_mapping():
    source = Path("scripts/qwen2vl_lora_train_v2.py").read_text(encoding="utf-8")
    assert "SOURCE_TO_IMAGE_DIR" not in source
