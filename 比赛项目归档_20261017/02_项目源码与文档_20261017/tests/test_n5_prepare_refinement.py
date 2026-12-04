from scripts.n5_prepare_refinement import sampling_assignment, stable_fraction_selected


def review(file_name: str, category: str) -> dict[str, str]:
    return {
        "file_name": file_name,
        "error_type": "FP",
        "semantic_category": category,
        "user_final_category": "",
    }


def test_positive_and_unreviewed_negative_are_not_repeated():
    assert sampling_assignment(1, review("positive.jpg", "烟雾/蒸汽")) == ("baseline", 1.0, 1, "")
    assert sampling_assignment(0, None) == ("baseline", 1.0, 1, "")


def test_primary_hard_negatives_follow_frozen_policy():
    assert sampling_assignment(0, review("smoke.jpg", "烟雾/蒸汽")) == (
        "hard_smoke_steam", 2.0, 2, "烟雾/蒸汽"
    )
    assert sampling_assignment(0, review("light.jpg", "灯光/车灯")) == (
        "hard_light_headlight", 2.0, 2, "灯光/车灯"
    )


def test_label_question_is_never_targeted():
    assert sampling_assignment(0, review("raw_fire_relabel_dp_20662.jpg", "标签疑问/疑似明火")) == (
        "label_question_excluded", 1.0, 1, "标签疑问/疑似明火"
    )


def test_fractional_selection_is_deterministic():
    first = stable_fraction_selected("example.jpg", 2)
    assert stable_fraction_selected("example.jpg", 2) is first
