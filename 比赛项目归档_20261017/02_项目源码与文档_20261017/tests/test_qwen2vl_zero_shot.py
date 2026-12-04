"""Test parse_yes_no handles EN, ZH, ambiguous, and edge cases."""
import sys

sys.path.insert(0, ".")
from scripts.qwen2vl_zero_shot import parse_yes_no


def test_english_caps():
    assert parse_yes_no("YES") == 1
    assert parse_yes_no("NO") == 0
    assert parse_yes_no("Yes") == 1
    assert parse_yes_no("No") == 0


def test_english_lowercase():
    assert parse_yes_no("yes") == 1
    assert parse_yes_no("no") == 0


def test_chinese_affirmative():
    assert parse_yes_no("是的") == 1
    assert parse_yes_no("是的，图片里有明火") == 1
    assert parse_yes_no("有火") == 1
    assert parse_yes_no("有明火") == 1


def test_chinese_negative():
    assert parse_yes_no("没有") == 0
    assert parse_yes_no("无") == 0
    assert parse_yes_no("没有火") == 0


def test_whitespace_and_punct():
    assert parse_yes_no("  YES  ") == 1
    assert parse_yes_no("\nNO\n") == 0
    assert parse_yes_no("  是的  ") == 1


def test_ambiguous_defaults_to_no():
    """Spec is precision-first: ambiguous → NO (0)."""
    assert parse_yes_no("maybe") == 0
    assert parse_yes_no("unclear") == 0


def test_english_with_sentence():
    assert parse_yes_no("Therefore, YES") == 1
    assert parse_yes_no("I think NO") == 0


if __name__ == "__main__":
    test_english_caps()
    test_english_lowercase()
    test_chinese_affirmative()
    test_chinese_negative()
    test_whitespace_and_punct()
    test_ambiguous_defaults_to_no()
    test_english_with_sentence()
    print("all tests passed")