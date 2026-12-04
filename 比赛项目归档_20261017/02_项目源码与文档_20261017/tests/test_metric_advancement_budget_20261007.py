from datetime import datetime, timezone
import pytest
from scripts.metric_advancement_execution_20261007.budget import (
    new_ledger, open_session, close_session, load_json, spent, admit_stage, money,
    visual_workload, estimate_visual)


def test_actual_session_idle_time_reserve_and_shutdown_evidence(tmp_path):
    path = tmp_path / 'budget.json'
    new_ledger(path)
    open_session(path, 'new_host', '2026-10-07T00:00:00+00:00', '1.45',
                 'user recorded platform billing start', 'platform price observed')
    now = datetime(2026, 10, 8, tzinfo=timezone.utc)
    ledger = load_json(path)
    assert spent(ledger, now) == money('34.8')
    assert admit_stage(ledger, 101, '1.45', kind='research', scope_authorized=True, now=now)['allowed'] is False
    assert admit_stage(ledger, 101, '1.45', kind='production', scope_authorized=True, now=now)['allowed'] is True
    assert not admit_stage(ledger, 1, '1.45', kind='engineering', scope_authorized=False, now=now)['allowed']
    with pytest.raises(ValueError, match='billing ended'):
        close_session(path, 'new_host', now.isoformat(), '')
    close_session(path, 'new_host', now.isoformat(), 'platform shutdown confirmed')
    assert spent(load_json(path), datetime(2026, 10, 9, tzinfo=timezone.utc)) == money('34.8')


def test_invalid_price_clock_duplicate_or_negative_not_free(tmp_path):
    path = tmp_path / 'budget.json'
    new_ledger(path)
    for invalid in (True, '-1', 'NaN', 'Infinity'):
        with pytest.raises(ValueError):
            money(invalid)
    with pytest.raises(ValueError):
        open_session(path, 'x', '2026-10-07T00:00:00', '0', '', '')
    open_session(path, 'x', '2026-10-07T00:00:00Z', '1.45', 'start', 'price')
    with pytest.raises(ValueError, match='overwritten'):
        open_session(path, 'x', '2026-10-07T01:00:00Z', '1.45', 'start', 'price')
    with pytest.raises(ValueError, match='predates'):
        spent(load_json(path), datetime(2026, 10, 6, tzinfo=timezone.utc))
    late = datetime(2026, 10, 15, 4, tzinfo=timezone.utc)
    result = admit_stage(load_json(path), 1, '1.45', kind='research', scope_authorized=True, now=late)
    assert 'RESEARCH_START_DEADLINE' in result['problems']


def test_workload_partial_reuse_and_class_weighting():
    sizes = [(0, 8), (57, 25), (339, 147), (178, 9), (290, 47)]
    records = [{'fold': fold, 'label': label} for fold, (p, n) in enumerate(sizes)
               for label in ([1] * p + [0] * n)]
    full = visual_workload(records)
    pilot = visual_workload(records, phase='pilot')
    rest = visual_workload(records, phase='rest')
    assert full['train_members_sum_per_arm'] == 11000
    assert full['image_visits_two_arms'] == 440000
    assert full['optimizer_updates_two_arms'] == 55320
    assert pilot['train_members_sum_per_arm'] == 2456
    assert pilot['image_visits_two_arms'] + rest['image_visits_two_arms'] == 440000
    timing = {'frozen_positive_seconds_per_image': .1, 'frozen_negative_seconds_per_image': .05,
              'adapted_positive_seconds_per_image': .8, 'adapted_negative_seconds_per_image': .6,
              'cache_seconds': 1, 'rgb_scoring_seconds': 2, 'upload_seconds': 3,
              'environment_seconds': 4, 'recovery_seconds': 5}
    estimate = estimate_visual(records, timing)
    assert estimate['measured_seconds_before_buffer'] == pytest.approx(20 * (8640 * .9 + 2360 * .65) + 15)
    assert estimate['forecast_hours'] == pytest.approx(estimate['measured_seconds_before_buffer'] * 1.25 / 3600)
