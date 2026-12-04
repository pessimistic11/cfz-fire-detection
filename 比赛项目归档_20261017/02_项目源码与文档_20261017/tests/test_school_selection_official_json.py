import json

import pytest

from scripts.school_selection.official_json import (
    SubmissionError,
    read_submission,
    submission_from_jsonl,
    validate_submission,
    write_submission,
)


def test_export_and_validate_round_trip(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        '\n'.join([
            json.dumps({"file_name": "b.jpg", "final_label": 0}),
            json.dumps({"file_name": "a.jpg", "final_label": 1}),
        ]) + '\n',
        encoding="utf-8",
    )
    submission = submission_from_jsonl(predictions)
    validated = validate_submission(submission, ["a.jpg", "b.jpg"])
    output = tmp_path / "submission.json"
    write_submission(output, validated)
    assert read_submission(output) == {"a.jpg": 1, "b.jpg": 0}


@pytest.mark.parametrize("bad", ["1", 1.0, True, None, 2, -1])
def test_rejects_non_integer_binary_values(bad):
    with pytest.raises(SubmissionError, match="integer 0 or 1"):
        validate_submission({"a.jpg": bad}, ["a.jpg"])


def test_rejects_missing_and_extra_names():
    with pytest.raises(SubmissionError, match="filename mismatch"):
        validate_submission({"wrong.jpg": 1}, ["a.jpg"])


def test_rejects_duplicate_json_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"a.jpg": 0, "a.jpg": 1}', encoding="utf-8")
    with pytest.raises(SubmissionError, match="duplicate JSON key"):
        read_submission(path)


def test_rejects_duplicate_jsonl_members(tmp_path):
    path = tmp_path / "duplicate.jsonl"
    path.write_text(
        '{"file_name":"a.jpg","final_label":0}\n'
        '{"file_name":"a.jpg","final_label":1}\n',
        encoding="utf-8",
    )
    with pytest.raises(SubmissionError, match="duplicate prediction filename"):
        submission_from_jsonl(path)

