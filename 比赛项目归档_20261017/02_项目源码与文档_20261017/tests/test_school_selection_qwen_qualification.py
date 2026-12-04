import json

from scripts.school_selection.build_qwen_qualification import build


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_qualification_is_balanced_and_source_isolated(tmp_path):
    train = tmp_path / "train.jsonl"
    evaluation = tmp_path / "eval.jsonl"
    _write(train, [
        {"file_name": f"t{i}.jpg", "label": i % 2, "source_family": "train_family"}
        for i in range(20)
    ])
    _write(evaluation, [
        {"file_name": f"e{i}.jpg", "label": i % 2, "source_family": "eval_family"}
        for i in range(6)
    ])
    summary = build(train, evaluation, tmp_path / "out", per_label=5, seed=7)
    assert summary["train_n"] == 10
    assert summary["train_by_label"] == {0: 5, 1: 5}
    assert summary["source_overlap"] == []
