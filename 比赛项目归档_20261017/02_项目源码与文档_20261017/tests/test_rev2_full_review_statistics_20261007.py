"""Checks for independent review boundaries, not model-score targets."""
import itertools
import json
import math
from fractions import Fraction

import numpy as np
import pytest

from scripts.rev2_full_review_20261007.statistics import (
    basic_metrics, bootstrap, choose_threshold, confusion, construct_inner_pool,
    load_csv, load_json, metrics, paired_migration, probability, run, unique_members,
)


@pytest.mark.parametrize("value", [True, False, None, float("nan"), float("inf"), -0.1, 1.1, "true", "NaN", {}, []])
def test_probability_rejects_invalid(value):
    with pytest.raises(ValueError):
        probability(value)


def test_boundary_and_duplicate_scores_are_indivisible():
    c = confusion([0, 1, 1, 0], [.4, .4, .9, .1], [.4] * 4)
    assert c == dict(tp=2, fp=1, fn=0, tn=1)
    threshold, c = choose_threshold([0, 1, 1, 0], [.4, .4, .9, .1])
    assert .1 < threshold <= .4
    assert c == dict(tp=2, fp=1, fn=0, tn=1)


def test_all_positive_optimum_and_probability_domain_midpoint():
    t, c = choose_threshold([1, 1, 1], [.2, .4, .8])
    assert t == .1 and c == dict(tp=3, fp=0, fn=0, tn=0)
    assert choose_threshold([0, 1], [0., 1.])[0] == .5


def test_negative_only_na_does_not_destroy_counts():
    rows = [dict(label=0, score=.5, threshold=.4), dict(label=0, score=.1, threshold=.4)]
    m = metrics(rows)
    assert (m["fp"], m["tn"], m["specificity"]) == (1, 1, .5)
    assert m["f1"] is m["recall"] is m["roc_auc"] is m["pr_auc_average_precision"] is None


def brute_threshold(labels, scores):
    values = sorted(set(scores))
    best = None
    answer = None
    for low, high in zip([0.] + values, values + [1.]):
        t = (low + high) / 2
        if high > low and t <= low:
            t = high
        c = confusion(labels, scores, [t] * len(scores))
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        d = 2 * tp + fp + fn
        rank = (Fraction(2 * tp, d) if d else Fraction(0),
                Fraction(tp, tp + fn) if tp + fn else Fraction(0), high - low, -t)
        if best is None or rank > best:
            best, answer = rank, (t, c)
    return answer


def test_incremental_scan_matches_exhaustive_rational_scan():
    rng = np.random.default_rng(82)
    for _ in range(80):
        labels = rng.integers(0, 2, size=12).tolist()
        scores = rng.choice([0., .1, .2, .5, .5000000000000001, .9, 1.], size=12).tolist()
        assert choose_threshold(labels, scores) == brute_threshold(labels, scores)


@pytest.mark.parametrize("low", [.5, 0., math.nextafter(1., 0.)])
def test_unrepresentable_midpoint_uses_upper_boundary(low):
    high = math.nextafter(low, 1.)
    threshold, c = choose_threshold([0, 1], [low, high])
    assert threshold == high
    assert c == dict(tp=1, fp=0, fn=0, tn=1)


def toy_roles():
    official = {str(f): dict(label=f % 2, fold=f, source_family=str(f)) for f in range(5)}
    roles = {f"inner_o{o}_i{i}": {str(i): .2 + i * .1} for o in range(5) for i in range(5) if o != i}
    return official, dict(yn=roles, visual=dict(adapted=roles, frozen=roles))


def test_rebuilt_real_role_pool_ignores_outer_labels():
    official, roles = toy_roles()
    for outer in range(5):
        original = {n: r["label"] for n, r in official.items()}
        altered = {n: 1 - r["label"] if r["fold"] == outer else r["label"] for n, r in official.items()}
        one = construct_inner_pool(outer, "adapted", "main", roles, official, original)
        two = construct_inner_pool(outer, "adapted", "main", roles, official, altered)
        assert one == two and str(outer) not in one[0]
        assert choose_threshold(one[1], one[2]) == choose_threshold(two[1], two[2])


def test_inner_role_contamination_is_rejected():
    official, roles = toy_roles()
    roles["yn"]["inner_o0_i1"]["0"] = .8
    with pytest.raises(ValueError, match="member/source"):
        construct_inner_pool(0, "adapted", "main", roles, official, {n: r["label"] for n, r in official.items()})


def test_duplicate_members_and_json_object_keys_rejected(tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        unique_members([dict(file_name="a"), dict(file_name="a")])
    path = tmp_path / "bad.json"
    path.write_text('{"a": 1, "a": 2}')
    with pytest.raises(ValueError, match="Duplicate JSON"):
        load_json(path)
    path.write_text('{"a": NaN}')
    with pytest.raises(ValueError, match="Non-finite"):
        load_json(path)


def test_ragged_or_duplicate_csv_columns_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    for value in ("a,a\n1,2\n", "a,b\n1,2,3\n", "a,b\n1\n"):
        path.write_text(value)
        with pytest.raises(ValueError):
            load_csv(path)


def test_existing_output_refused_before_reading_inputs(tmp_path):
    with pytest.raises(FileExistsError):
        run(tmp_path / "missing", tmp_path / "missing", tmp_path / "missing", tmp_path)


def test_paired_migration_counts_repair_and_new_errors():
    official = {"a": dict(label=0, fold=0, source_family="zero"),
                "b": dict(label=1, fold=1, source_family="one")}
    ref = {"a": dict(score=.8, threshold=.5), "b": dict(score=.8, threshold=.5)}
    new = {"a": dict(score=.2, threshold=.5), "b": dict(score=.2, threshold=.5)}
    summary, rows = paired_migration(ref, new, official)
    assert summary["overall"] == {"FP_repaired": 1, "FN_introduced": 1}
    assert len(rows) == 2


def test_bootstrap_lists_all_ordered_families_and_preserves_na():
    official = {str(f): dict(label=int(f != 0), fold=f, source_family=str(f)) for f in range(5)}
    group = {n: dict(label=r["label"], score=float(r["label"]), threshold=.5) for n, r in official.items()}
    rows, summary = bootstrap(dict(main=group, control=group), official)
    assert len(rows) == 3125 and len({r["sources"] for r in rows}) == 3125
    assert rows[0]["sources"] == "00000" and rows[0]["main_f1"] is None
    assert summary["main_f1"]["valid"] == 3124 and summary["main_f1"]["na"] == 1
    assert summary["main_minus_control_f1"]["q025_q50_q975"] == [0., 0., 0.]
