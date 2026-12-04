from scripts.school_selection.train_b5_reviewer import fuse_candidate_reviewer


FUSION = {
    "review_score_max": 0.2,
    "candidate_visible_fire_probability_min": 0.5,
    "veto_when_all_candidates_below_threshold": True,
}


def test_b5_never_rescues_b0_negative():
    assert fuse_candidate_reviewer(0, 0.01, [0.99], FUSION) == (0, "b0_negative_protected_no_rescue")


def test_b5_protects_high_confidence_positive():
    assert fuse_candidate_reviewer(1, 0.3, [0.01], FUSION) == (1, "high_confidence_b0_positive_protected")


def test_b5_vetoes_only_when_all_candidates_are_below_threshold():
    assert fuse_candidate_reviewer(1, 0.1, [0.2, 0.49], FUSION)[0] == 0
    assert fuse_candidate_reviewer(1, 0.1, [0.2, 0.5], FUSION)[0] == 1


def test_empty_candidates_fall_back_to_b0():
    assert fuse_candidate_reviewer(1, 0.1, [], FUSION) == (1, "no_valid_candidate_b0_fallback")
