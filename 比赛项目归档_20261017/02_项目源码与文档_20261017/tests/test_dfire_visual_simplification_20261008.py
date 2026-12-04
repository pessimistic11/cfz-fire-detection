"""The shortened review must never admit an unreviewed eligible acceptance."""
import csv
import pytest

from scripts.dfire_visual_release_revision_20261008 import simplify
from scripts.dfire_visual_release_20261007.review import sha


def fixture(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    (source / 'attempt3').mkdir(parents=True)
    member = source / 'attempt3/local_train_audit_members_20261007.csv'
    with member.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['file_name', 'sha256', 'component_id'])
        writer.writeheader()
        writer.writerows([{'file_name': f'{i}.jpg', 'sha256': str(i) * 64, 'component_id': f'c{i}'} for i in range(1, 4)])
    authorization = tmp_path / 'authorization_20261008.md'
    authorization.write_text('User requested a shorter audit; rejected rows excluded.', encoding='utf8')
    monkeypatch.setattr(simplify, 'SOURCE', source)
    monkeypatch.setattr(simplify, 'AUTHORIZATION', authorization)
    rows = {str(i): {'component_id': f'c{i}'} for i in range(1, 4)}
    first = {'1': {'decision': 'accept'}, '2': {'decision': 'uncertain'}, '3': {'decision': 'reject'}}
    contract = {'mode': simplify.MODE, 'authorization_path': str(authorization),
                'authorization_sha256': sha(authorization), 'source_members_sha256': sha(member),
                'held_members': [], 'hold_evidence': {}, 'required_members': ['1'],
                'excluded_members': {'2': 'primary_uncertain', '3': 'primary_reject'}}
    return rows, first, contract


def test_excluded_rows_need_no_second_but_all_eligible_acceptances_do(tmp_path, monkeypatch):
    rows, first, contract = fixture(tmp_path, monkeypatch)
    required, held = simplify.required_members(rows, first, contract, {})
    assert required == {'1'} and not held
    contract['required_members'] = []
    with pytest.raises(ValueError, match='omitted an eligible'):
        simplify.required_members(rows, first, contract, {})


def test_primary_exclusion_cannot_silently_become_eligible(tmp_path, monkeypatch):
    rows, first, contract = fixture(tmp_path, monkeypatch)
    first['2']['decision'] = 'accept'
    with pytest.raises(ValueError, match='omitted an eligible'):
        simplify.required_members(rows, first, contract, {})


def test_a_scene_hold_requires_valid_source_and_bound_evidence(tmp_path, monkeypatch):
    rows, first, contract = fixture(tmp_path, monkeypatch)
    proof = tmp_path / 'actual_scene_hold_20261008.json'
    proof.write_text('Observed scene similarity; conservatively excluded.', encoding='utf8')
    contract.update(held_members=[{'file_name': '1.jpg', 'image_sha256': '1' * 64, 'component_id': 'c1'}],
                    required_members=[], excluded_members={'1': 'held_component', '2': 'primary_uncertain', '3': 'primary_reject'})
    with pytest.raises(ValueError, match='lack bound evidence'):
        simplify.required_members(rows, first, contract, {})
    contract['hold_evidence'] = {str(proof): sha(proof)}
    assert simplify.required_members(rows, first, contract, {}) == (set(), {'c1'})
    contract['held_members'][0]['component_id'] = 'other'
    with pytest.raises(ValueError, match='hold source mismatch'):
        simplify.required_members(rows, first, contract, {})


def test_changed_user_scope_and_hold_evidence_refused(tmp_path, monkeypatch):
    rows, first, contract = fixture(tmp_path, monkeypatch)
    contract['authorization_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='authorization changed'):
        simplify.required_members(rows, first, contract, {})
