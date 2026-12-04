"""Controlled coverage counterexample for the old sealed battery; no model scores."""
from pathlib import Path


def test_old_battery_does_not_exercise_fusion_and_its_refusal_guard_is_vacuous(tmp_path, monkeypatch):
    from scripts.f1_candidate_delivery_20261007 import accept, detector
    names = [f'probe_{i}.jpg' for i in range(4)]
    paths = [Path(n) for n in names]
    config = {'candidate': 'F_official', 'threshold': .15, 'FINAL_YN_seeds': [1, 2, 3]}
    monkeypatch.setattr(accept, 'load_pack', lambda _: {'config': config, 'pack_sha256': 'controlled_probe'})
    monkeypatch.setattr(accept, '_sample_scores', lambda *_: [dict(file_name=n, score=.01, view_logits=[-4.6] * 21) for n in names])
    monkeypatch.setattr(accept, '_variant_samples', lambda *_: [])
    monkeypatch.setattr(accept, 'environment', lambda *_: {'controlled_probe': True})
    # Deliberately broken validators: the battery still records all six refusals.
    monkeypatch.setattr(accept, 'validate_submission', lambda *_: True)
    monkeypatch.setattr(accept, 'read', lambda *_: {'a.jpg': 1})
    calls = []

    def fake_score(out, checkpoint, images, **kwargs):
        calls.append(str(checkpoint))
        return {n: .9 for n in names}, [[n, '.9'] for n in names]

    monkeypatch.setattr(detector, 'score_images', fake_score)
    result = accept.battery(tmp_path / 'pack', paths, tmp_path)
    assert result['pass'] is True and result['invalid_submissions_refused'] == 6
    assert result['labels'] == {n: 0 for n in names}
    assert (.01 + .9) / 2 >= config['threshold']  # Actual fusion would label 1.
    assert len(calls) == 2 and all('seed1/' in c.replace('\\', '/') for c in calls)
    assert result['single_vs_batch_labels_equal'] is True  # Assigned, not measured here.
